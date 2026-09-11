"""Stellar-rotation / spot-crossing consistency check (docs/ROADMAP.md item 6.0.3, part b).

Characterizes a star's own out-of-transit photometric variability (rotation period + modulation
amplitude), then asks whether a single observed dip's timing/shape is better explained by the
star's spots than by an occulting body.

TWO DISTINCT ASTROPHYSICAL INTERPRETATIONS, DELIBERATELY KEPT AS SEPARATE RESULT FIELDS
---------------------------------------------------------------------------------------
These have OPPOSITE implications for a genuine planet, so conflating them into one boolean would
be a correctness bug, not a simplification:

1. `has_in_transit_spot_bump` -- a genuine transit whose shape is locally perturbed because the
   planet occulted a starspot underneath its chord. This is evidence *FOR* a real occulting body
   (something small and opaque physically crossed a specific spot), not against one. K2-25b
   (David et al. 2019, arXiv:1912.05552) and TOI-3884b (Almenara et al. 2022, arXiv:2302.04757;
   Libby-Roberts et al. 2023) are both CONFIRMED planets whose in-transit spot-crossing bumps are
   used as supporting evidence -- TOI-3884b's repeated bump even constrains the spot's location
   and the system's obliquity. Detecting a bump therefore NEVER sets `flagged_as_spot_like`.

2. `flagged_as_spot_like` -- the actual false-positive mode: a starspot or spot group rotating
   across the visible stellar disk producing a transit-shaped brightness dip with NO orbiting
   body at all. For an N=1 candidate (this project's regime -- see the Phase 6.0 preamble in
   docs/ROADMAP.md) there is no phase-folding to fall back on, so this check is one of the few
   available N-agnostic discriminants.

PERMANENT CAPABILITY GAP -- SINGLE-BAND PHOTOMETRY ONLY
------------------------------------------------------
The spot-crossing literature above leans heavily on a *color* test: a starspot is a temperature
(hence strongly chromatic) feature, so a spot-induced dip's depth varies with wavelength, whereas
a planetary transit's depth is essentially achromatic. This project has ONLY single-band TESS
photometry (~600-1000 nm, one broad filter). The color-independence test is therefore NOT
available here, and never will be from this data -- that is a permanent capability gap of the
input data, not a TODO in this module. Every `SpotCrossingCheckResult.reason` carries
`SINGLE_BAND_CAVEAT` to keep this in front of any caller who reads a result.

WHY THERE IS NO HARD FALSE-ALARM-PROBABILITY GATE
-------------------------------------------------
`astropy.timeseries.LombScargle.false_alarm_probability`'s analytic methods (Baluev and friends)
assume independent, white, Gaussian residuals. TESS photometry is nothing of the sort: it carries
strong correlated (red) noise from scattered light, pointing jitter, thermal ramps, and
detrending residuals. Under red noise the analytic FAP is wildly anti-conservative, so a naive
`FAP < 0.01` significance gate is essentially ALWAYS satisfied -- a permanently-open gate is not
a filter. The FAP is still reported verbatim for transparency, but no flagging decision in this
module depends on it. Significance is judged instead on physically-interpretable quantities:
`rotation_is_usable()` requires a modulation amplitude well above the measured photometric noise
and a period comfortably inside the observed baseline rather than pressed against the search
ceiling (which indicates an under-constrained/aliased fit to a long-timescale trend), and
`rotation_peak_contrast()` requires the periodogram peak to be NARROW -- to stand well above the
power at neighbouring frequencies. That last one is load-bearing: red noise readily produces a
periodogram peak at a *plausible* period with a *large* fitted amplitude, so amplitude and period
bounds alone do not separate it from rotation. What red noise cannot fake is the peak's shape --
its spectrum is a broad power-law hump, while a coherent modulation is a spike that collapses to
the noise floor a factor of ~2 away in frequency. `tests/vetting/test_spot_crossing.py` pins this
with a red-noise fixture whose FAP is ~0 and whose fitted amplitude clears the amplitude gate,
while the peak-contrast gate rejects it.

WHY AN ASYMMETRY STATISTIC CANNOT DRIVE A FLAG ON ITS OWN
---------------------------------------------------------
This project's own gap-recall-impact work (PRs #110-#115; see docs/ROADMAP.md Phase 6.0 and
`src/meridia/evolution/gap_recall_impact.py`) measured that ~70-74% of injected transit windows
in its single-sector TESS data overlap a quality-mask gap. Missing ingress or egress cadences is the MAJORITY case here, not an
edge case, and a naive ingress-vs-egress depth-balance statistic computed over gapped data reads
"asymmetric" for a perfectly symmetric transit simply because half of one shoulder is absent. So:
the per-side coverage is checked first, a gapped side sets `gap_aware_asymmetry_caveat=True` and
suppresses the asymmetry score entirely (NaN), and even when fully measurable the asymmetry score
is only ever *supporting* detail in `reason` -- `flagged_as_spot_like` requires positive
rotation-consistency evidence (usable rotation period + dip timescale, amplitude and rotational
phase all consistent with a spot feature). Asymmetry alone never flags anything.

NOTE (roadmap 6.0.8): `_side_is_gapped` below is an independent implementation of "is this side
gapped," NOT a caller of `evolution/gap_recall_impact.py::build_coverage_lookup_for_rows` -- it
also checks `MAX_INTERNAL_GAP_CADENCES`, which the continuous coverage-fraction model in
`data/quality_gaps.py::window_coverage_fraction` does not. A future unification target, not done
in this change.

ROADMAP ITEM 6.0.3(a) -- PIXEL-LEVEL CENTROID / DIFFERENCE-IMAGING CHECK -- DELIBERATELY NOT BUILT
--------------------------------------------------------------------------------------------------
Roadmap item 6.0.3 pairs the check implemented here with a pixel-level centroid /
difference-imaging offset check (the LEO-Vetter, arXiv:2509.10619, technique). That half was
deliberately NOT built in this change -- not even as a stub -- because an adversarial plan-critic
review of its design found three problems, two of them ship-blocking:

1. **Cache-key collision (ship-blocking).** The proposed implementation extended
   `src/meridia/data/download.py`'s cache manifest with a target-pixel-file product type keyed the
   same way light curves are keyed. TPF and light-curve entries for the same star would have
   collided on that key, silently overwriting/corrupting existing light-curve cache entries --
   a data-loss bug affecting already-working code paths, not just the new one.
2. **Centroid-shift formula off by ~2 orders of magnitude (ship-blocking).** The planned
   flux-weighted centroid-shift magnitude did not match the actual physics. A background
   contaminant's induced in/out centroid shift goes as roughly
   `separation * depth * (1 - flux_fraction)` -- the depth factor makes the real shift a small
   fraction of a pixel for realistic depths, ~100x smaller than the planned formula produced. A
   threshold tuned against the wrong formula would have flagged (or cleared) essentially
   everything.
3. **"Data already on hand" is not true for pixel data.** The roadmap's Phase 6.0 sequencing text
   justifies 6.0.1-6.0.4 as software-only work over data this repo already fetches. Nothing in
   this repo fetches target pixel files today; doing so needs genuinely new MAST-fetching
   infrastructure, cache schema work, and its own quality/aperture handling -- much closer in kind
   to the roadmap's own explicitly-deferred Addendum items (6.0.5-6.0.7) than to the rest of 6.0.

Recommendation for a future reader: resequence 6.0.3(a) as its own roadmap item with a corrected
design -- proper difference imaging (or at minimum a corrected in/out flux-weighted centroid
formula with realistic uncertainty propagation, validated against a known-offset case), plus a
non-colliding extension to the download cache manifest -- rather than bolting it onto this one.
That is why item 6.0.3 is only half-covered by this module.

Standalone by design: like `fpp.py` and `period_posterior.py`, nothing here is wired into
`evolution/`, `detectors/`, or the promotion gate, and nothing here touches the network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.timeseries import LombScargle

from meridia.detectors.base import Candidate

# Appended to every SpotCrossingCheckResult.reason. See the module docstring: the color test the
# spot-crossing literature uses is unavailable from single-band TESS photometry, permanently.
SINGLE_BAND_CAVEAT = (
    "SINGLE-BAND CAVEAT: TESS provides one broad photometric band, so the chromatic "
    "(color-dependent depth) test used by the K2-25 / TOI-3884b spot-crossing literature is not "
    "available for this candidate. This is a permanent limitation of the input data, not a "
    "pending TODO; a spot-vs-planet call made here rests on timing/shape evidence alone."
)

# --- rotation-usability thresholds ---------------------------------------------------------
# Modulation semi-amplitude must exceed this multiple of the per-point photometric scatter.
# Deliberately NOT a FAP threshold -- see the module docstring.
MIN_AMPLITUDE_NOISE_RATIO = 3.0
# A recovered period this close to the search ceiling is treated as under-constrained (a slow
# trend or an alias fitted at the edge of the searchable range), not as a measured rotation.
MAX_PERIOD_CEILING_FRACTION = 0.8
# Fewer out-of-transit samples than this and no periodogram is attempted at all.
MIN_ROTATION_SAMPLES = 50
# How far the periodogram peak must stand above its own local continuum. This -- not the FAP --
# is what separates a real narrow rotation peak from the broad, smoothly-rising spectrum of
# correlated (red) noise. See `rotation_peak_contrast`.
MIN_PEAK_CONTRAST = 100.0
# The peak's power is compared against the median power over neighbouring frequencies within this
# multiplicative factor, excluding the peak's own immediate width.
PEAK_CONTRAST_NEIGHBOURHOOD_FACTOR = 3.0
PEAK_CONTRAST_EXCLUSION_FACTOR = 1.3

# --- spot-vs-transit consistency thresholds ------------------------------------------------
# A dip occupying at least this fraction of a rotation cycle is on the timescale a spot
# feature carried across the disk by rotation can produce. A genuine planetary transit around a
# star rotating at P_rot is under no obligation to obey any particular dip/P_rot ratio, but the
# regime where a rotational feature is *mistakable* for a transit is fast rotators, where the two
# timescales converge.
MIN_DIP_ROTATION_DUTY = 0.05
# The dip may not be much deeper than the rotational modulation the same spots produce
# out-of-transit; a dip far deeper than the star's own variability needs an occulter.
MAX_DEPTH_AMPLITUDE_RATIO = 3.0
# |phase| distance from the rotational brightness MINIMUM (spot group facing the observer) within
# which a dip is "rotation-phase consistent". 0.25 = the half of the cycle centered on minimum.
MAX_PHASE_OFFSET_FROM_MINIMUM = 0.25

# --- shape / gap thresholds ----------------------------------------------------------------
# Fraction of the cadences expected on one side of the transit that must actually be present
# (finite flux) for that side's shape to be considered measurable.
MIN_SIDE_COVERAGE_FRACTION = 0.75
# An internal spacing between consecutive finite samples larger than this multiple of the median
# cadence counts as a gap even when the overall coverage fraction looks acceptable.
MAX_INTERNAL_GAP_CADENCES = 2.5
# In-transit core used for bump detection, as a fraction of the full duration on each side of
# the epoch -- narrow enough to exclude the ingress/egress walls.
BUMP_CORE_HALF_WIDTH_FRACTION = 0.4
# A bump must be this many consecutive core samples above the smooth in-transit shape, each by
# at least BUMP_SIGMA times the photometric noise.
BUMP_MIN_CONSECUTIVE = 3
BUMP_SIGMA = 3.0


@dataclass(frozen=True)
class RotationCharacterization:
    """Lomb-Scargle characterization of a star's out-of-transit variability.

    `false_alarm_probability` is reported for transparency ONLY. Do not gate on it -- see the
    module docstring's red-noise discussion. Use `rotation_is_usable()` instead.
    """

    period_days: float | None
    amplitude_ppm: float
    power: float
    false_alarm_probability: float
    # The actual maximum period searched. Needed to interpret a None (or a ceiling-pinned)
    # result: "no rotation found" means "none found below this bound", nothing more.
    period_search_max_days: float


@dataclass(frozen=True)
class SpotCrossingCheckResult:
    rotation: RotationCharacterization
    phase_at_dip: float | None
    asymmetry_score: float
    # Interpretation #1: a genuine transit perturbed by an occulted starspot. Supporting evidence
    # FOR a real occulting body. Never contributes to `flagged_as_spot_like`.
    has_in_transit_spot_bump: bool
    # Interpretation #2: the dip itself may be rotational modulation with no occulting body.
    flagged_as_spot_like: bool
    reason: str
    # True when ingress and/or egress coverage is gapped, so the asymmetry statistic is degraded
    # or unavailable (`asymmetry_score` is NaN) and played no part in the flagging decision.
    gap_aware_asymmetry_caveat: bool


def _finite_mask(time: np.ndarray, flux: np.ndarray) -> np.ndarray:
    return np.isfinite(time) & np.isfinite(flux)


def _relative_flux(flux: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (flux/median - 1, median). Median over finite samples only."""
    finite = flux[np.isfinite(flux)]
    median = float(np.median(finite)) if finite.size else 1.0
    if median == 0.0 or not np.isfinite(median):
        median = 1.0
    return flux / median - 1.0, median


def _point_to_point_noise(y: np.ndarray) -> float:
    """Robust per-point scatter (relative units) from the MAD of successive differences.

    Successive differencing removes any smooth astrophysical variability, so this measures the
    photometric noise floor rather than the rotational signal we are trying to weigh against it.
    """
    y = y[np.isfinite(y)]
    if y.size < 3:
        return 0.0
    diffs = np.diff(y)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    return 1.4826 * mad / np.sqrt(2.0)


def _median_cadence(time: np.ndarray) -> float:
    t = np.sort(time[np.isfinite(time)])
    if t.size < 2:
        return 0.0
    diffs = np.diff(t)
    diffs = diffs[diffs > 0]
    return float(np.median(diffs)) if diffs.size else 0.0


def _fit_sinusoid_components(
    time: np.ndarray, y: np.ndarray, period_days: float
) -> tuple[float, float]:
    """Least-squares fit of `a + b*cos(wt) + c*sin(wt)` at a FIXED period, on absolute time.

    Returns `(semi_amplitude, phi)` where `b*cos(wt) + c*sin(wt) = amp * cos(w*t - phi)`. Because
    the fit uses absolute time, `phi` from two different time spans is directly comparable.
    """
    mask = np.isfinite(time) & np.isfinite(y)
    t = time[mask]
    v = y[mask]
    if t.size < 4 or period_days <= 0:
        return 0.0, float("nan")
    omega = 2.0 * np.pi / period_days
    design = np.column_stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)])
    coeffs, *_ = np.linalg.lstsq(design, v, rcond=None)
    _, b, c = (float(x) for x in coeffs)
    amplitude = float(np.hypot(b, c))
    if amplitude == 0.0:
        return 0.0, float("nan")
    return amplitude, float(np.arctan2(c, b))


def _fit_sinusoid_at_period(
    time: np.ndarray, y: np.ndarray, period_days: float
) -> tuple[float, float]:
    """`(semi_amplitude, epoch_of_minimum)` for the fixed-period sinusoid fit.

    The epoch of minimum is when the fitted modulation is faintest -- i.e. when the dominant spot
    group faces the observer, which is the phase reference a spot-crossing argument needs.
    """
    amplitude, phi = _fit_sinusoid_components(time, y, period_days)
    if amplitude == 0.0 or not np.isfinite(phi):
        return 0.0, float("nan")
    omega = 2.0 * np.pi / period_days
    # amp * cos(w*t - phi) is minimal where w*t - phi = pi.
    return amplitude, float((np.pi + phi) / omega)


def _mask_windows(time: np.ndarray, windows: list[tuple[float, float]]) -> np.ndarray:
    """Boolean mask, True where `time` falls OUTSIDE every window."""
    keep = np.ones(time.shape, dtype=bool)
    for start, end in windows:
        lo, hi = (start, end) if start <= end else (end, start)
        keep &= ~((time >= lo) & (time <= hi))
    return keep


def _resolve_max_period(time: np.ndarray, finite: np.ndarray, max_period_days: float | None):
    if max_period_days is not None:
        return float(max_period_days)
    if int(np.count_nonzero(finite)) < 2:
        return 0.0
    return float(time[finite].max() - time[finite].min()) / 2.0


def _oot_periodogram(
    time: np.ndarray,
    flux: np.ndarray,
    candidate_windows: list[tuple[float, float]],
    min_period_days: float,
    max_period_days: float,
):
    """Shared Lomb-Scargle over out-of-transit flux. Returns (ls, t, y, frequency, power) or None.

    Used by both `characterize_rotation` and `rotation_peak_contrast` so the two can never
    disagree about which samples, frequency grid or normalization the peak came from.
    """
    finite = _finite_mask(time, flux)
    oot = finite & _mask_windows(time, candidate_windows)
    if int(np.count_nonzero(oot)) < MIN_ROTATION_SAMPLES:
        return None
    if max_period_days <= min_period_days or min_period_days <= 0:
        return None

    t = time[oot]
    y, _ = _relative_flux(flux)
    y = y[oot]
    try:
        ls = LombScargle(t, y)
        frequency, power = ls.autopower(
            minimum_frequency=1.0 / max_period_days,
            maximum_frequency=1.0 / min_period_days,
            samples_per_peak=10,
        )
    except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
        return None
    if frequency.size == 0 or not np.any(np.isfinite(power)):
        return None
    return ls, t, y, frequency, power


def rotation_peak_contrast(
    time: np.ndarray,
    flux: np.ndarray,
    candidate_windows: list[tuple[float, float]],
    min_period_days: float = 0.1,
    max_period_days: float | None = None,
) -> float:
    """How far does the periodogram's peak stand above its own local continuum?

    This is the red-noise-aware significance measure that replaces the (useless, see the module
    docstring) analytic FAP gate. The shapes of the two spectra differ even when their peak
    heights do not:

    * Correlated (red) noise has a broad, smoothly rising power-law spectrum. Its highest bin is
      simply the top of a wide hump, so it barely exceeds the power at neighbouring frequencies.
    * A coherent rotational modulation is a NARROW peak: power collapses to the noise floor a
      factor of ~2 away in frequency, so the peak towers over its neighbourhood.

    Measured as `peak_power / median(power)` over frequencies within
    `PEAK_CONTRAST_NEIGHBOURHOOD_FACTOR` of the peak frequency, excluding the peak's own width
    (`PEAK_CONTRAST_EXCLUSION_FACTOR`). Being a LOCAL ratio, it is insensitive to the overall
    slope and normalization of the red-noise background.

    CALIBRATION HONESTY: `MIN_PEAK_CONTRAST` was set from the synthetic fixtures in
    `tests/vetting/test_spot_crossing.py`, where AR(1)-plus-trend red noise lands at contrast
    ~4-45 and a genuine sinusoidal rotator at ~5000 -- two orders of magnitude of margin, so the
    exact threshold is not delicate there. Real stellar rotation is only quasi-periodic (spot
    evolution and differential rotation broaden the peak), so this threshold deserves
    recalibration against real light curves before it gates anything in production. Nothing in
    this repo consumes it today; this package is standalone library code (see
    `meridia.vetting.__init__`).
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    resolved_max = _resolve_max_period(time, _finite_mask(time, flux), max_period_days)
    found = _oot_periodogram(time, flux, candidate_windows, min_period_days, resolved_max)
    if found is None:
        return 0.0
    _, _, _, frequency, power = found

    best = int(np.nanargmax(power))
    f0 = float(frequency[best])
    peak_power = float(power[best])
    if f0 <= 0 or peak_power <= 0:
        return 0.0

    near = PEAK_CONTRAST_NEIGHBOURHOOD_FACTOR
    excl = PEAK_CONTRAST_EXCLUSION_FACTOR
    neighbourhood = (
        (frequency > f0 / near)
        & (frequency < f0 * near)
        & ((frequency < f0 / excl) | (frequency > f0 * excl))
    )
    if int(np.count_nonzero(neighbourhood)) < 10:
        # Peak sits at the edge of the searched band: fall back to the whole band minus the peak.
        neighbourhood = (frequency < f0 / excl) | (frequency > f0 * excl)
    if int(np.count_nonzero(neighbourhood)) < 10:
        return 0.0

    continuum = float(np.median(power[neighbourhood]))
    if continuum <= 0:
        return float("inf")
    return peak_power / continuum


def characterize_rotation(
    time: np.ndarray,
    flux: np.ndarray,
    candidate_windows: list[tuple[float, float]],
    min_period_days: float = 0.1,
    max_period_days: float | None = None,
) -> RotationCharacterization:
    """Lomb-Scargle characterization of out-of-transit variability.

    `candidate_windows` (each `(start_btjd, end_btjd)`) are masked out first: leaving a transit
    in the periodogram input injects the transit's own timescale into the "stellar rotation"
    answer, which is precisely the confusion this check exists to resolve.

    `max_period_days` defaults to roughly HALF the actual observed baseline
    (`time.max() - time.min()`), not a hardcoded sector-length constant. A periodogram cannot
    meaningfully constrain a period longer than a fraction of its own baseline (fewer than two
    cycles observed), and the input baseline is a property of the data handed in -- a stitched
    multi-sector curve, a single sector, or a short test fixture all deserve different ceilings.
    The value actually used is returned in `period_search_max_days` so a `None` result is
    interpretable: it means "nothing found below this bound", not "this star does not rotate".

    NO HARD FALSE-ALARM-PROBABILITY GATE (deliberate). `false_alarm_probability` is computed with
    astropy's analytic 'baluev' method and returned verbatim, but NOTHING downstream keys off a
    `FAP < threshold` test. The reason is a model mismatch, not conservatism: the analytic FAP
    derivation assumes independent, white, Gaussian residuals, while TESS photometry carries
    strong correlated (red) noise from scattered light, pointing jitter, thermal ramps and
    detrending residuals. Under red noise the analytic FAP is drastically anti-conservative, so a
    `FAP < 0.01` gate on real TESS data is satisfied essentially always -- a gate that is always
    open filters nothing while *looking* like a significance test, which is worse than no gate.
    Significance is instead judged by `rotation_is_usable()` (modulation amplitude versus the
    measured photometric noise, and a period comfortably inside the search range rather than
    pinned against its ceiling) together with `rotation_peak_contrast()` (how narrow and isolated
    the peak is, which is what red noise cannot fake).
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)

    max_period_days = _resolve_max_period(time, _finite_mask(time, flux), max_period_days)

    empty = RotationCharacterization(
        period_days=None,
        amplitude_ppm=0.0,
        power=0.0,
        false_alarm_probability=1.0,
        period_search_max_days=max_period_days,
    )
    found = _oot_periodogram(time, flux, candidate_windows, min_period_days, max_period_days)
    if found is None:
        return empty
    ls, t, y, frequency, power = found

    best = int(np.nanargmax(power))
    best_power = float(power[best])
    period_days = float(1.0 / frequency[best])

    try:
        fap = float(ls.false_alarm_probability(best_power, method="baluev"))
    except (ValueError, ZeroDivisionError, NotImplementedError):
        fap = float("nan")

    amplitude, _ = _fit_sinusoid_at_period(t, y, period_days)

    return RotationCharacterization(
        period_days=period_days,
        amplitude_ppm=amplitude * 1e6,
        power=best_power,
        false_alarm_probability=fap,
        period_search_max_days=max_period_days,
    )


def rotation_is_usable(rotation: RotationCharacterization, noise_ppm: float) -> tuple[bool, str]:
    """Is this rotation characterization solid enough to reason from? Returns (usable, reason).

    Deliberately independent of `false_alarm_probability` -- see the module docstring. Two
    physically interpretable requirements:

    * **Amplitude plausibility.** The fitted modulation semi-amplitude must exceed
      `MIN_AMPLITUDE_NOISE_RATIO` times the per-point photometric scatter. A "period" whose
      amplitude is at the noise level explains nothing about a dip's depth, whatever its FAP.
    * **Period plausibility.** The period must sit below `MAX_PERIOD_CEILING_FRACTION` of the
      search ceiling. A peak pressed against the ceiling means the periodogram is fitting a slow
      trend or an alias over a baseline too short to constrain it, and the "period" is an
      artifact of where the search stopped.
    """
    if rotation.period_days is None:
        return False, "no rotation period recovered below the search ceiling"
    if not np.isfinite(noise_ppm) or noise_ppm <= 0:
        return False, "photometric noise level could not be estimated"
    ratio = rotation.amplitude_ppm / noise_ppm
    if ratio < MIN_AMPLITUDE_NOISE_RATIO:
        return False, (
            f"modulation amplitude {rotation.amplitude_ppm:.0f} ppm is only {ratio:.1f}x the "
            f"per-point scatter {noise_ppm:.0f} ppm (need "
            f"{MIN_AMPLITUDE_NOISE_RATIO:.0f}x); not a usable rotation signal"
        )
    ceiling = MAX_PERIOD_CEILING_FRACTION * rotation.period_search_max_days
    if rotation.period_days > ceiling:
        return False, (
            f"recovered period {rotation.period_days:.2f} d is pressed against the "
            f"{rotation.period_search_max_days:.2f} d search ceiling (>{ceiling:.2f} d); "
            "under-constrained by the observed baseline, likely a slow trend rather than rotation"
        )
    return True, (
        f"usable rotation: P={rotation.period_days:.3f} d, amplitude "
        f"{rotation.amplitude_ppm:.0f} ppm = {ratio:.1f}x the per-point scatter"
    )


def _side_is_gapped(
    time: np.ndarray, finite: np.ndarray, lo: float, hi: float, cadence: float
) -> bool:
    """Is the [lo, hi] interval missing cadences (deleted rows or non-finite flux)?"""
    if cadence <= 0 or hi <= lo:
        return True
    expected = (hi - lo) / cadence
    in_side = (time >= lo) & (time <= hi) & finite
    present = int(np.count_nonzero(in_side))
    if expected < 2 or present < 2:
        return True
    if present < MIN_SIDE_COVERAGE_FRACTION * expected:
        return True
    t_side = np.sort(time[in_side])
    # Include the distance to each edge so a side that is present-but-truncated still counts.
    spans = np.concatenate(([t_side[0] - lo], np.diff(t_side), [hi - t_side[-1]]))
    return bool(np.max(spans) > MAX_INTERNAL_GAP_CADENCES * cadence)


def _detect_in_transit_bump(
    time: np.ndarray,
    y: np.ndarray,
    finite: np.ndarray,
    epoch: float,
    duration: float,
    noise: float,
) -> bool:
    """Localized positive (brightening) excursion inside the transit core.

    The smooth transit shape (including limb-darkening curvature) is absorbed by a quadratic fit
    over the core; a spot crossing shows up as a run of consecutive strongly-positive residuals
    on top of it. Restricting to the core (`BUMP_CORE_HALF_WIDTH_FRACTION` of the duration on
    each side of the epoch) keeps the ingress/egress walls -- which a quadratic cannot model --
    out of the residuals.
    """
    if noise <= 0 or duration <= 0:
        return False
    half = BUMP_CORE_HALF_WIDTH_FRACTION * duration
    core = finite & (np.abs(time - epoch) <= half)
    if int(np.count_nonzero(core)) < 8:
        return False
    t = time[core] - epoch
    v = y[core]
    order = np.argsort(t)
    t, v = t[order], v[order]
    design = np.column_stack([np.ones_like(t), t, t**2])
    coeffs, *_ = np.linalg.lstsq(design, v, rcond=None)
    residual = v - design @ coeffs
    above = residual > BUMP_SIGMA * noise
    run = 0
    for flag in above:
        run = run + 1 if flag else 0
        if run >= BUMP_MIN_CONSECUTIVE:
            return True
    return False


def check_spot_crossing_consistency(
    time: np.ndarray,
    flux: np.ndarray,
    candidate: Candidate,
    rotation: RotationCharacterization,
) -> SpotCrossingCheckResult:
    """Test one dip against the star's own rotational variability.

    Sets two INDEPENDENT booleans (see the module docstring for why conflating them is a bug):

    * `has_in_transit_spot_bump` -- a localized brightening inside the dip, K2-25 / TOI-3884b
      style. Evidence FOR a real occulting body. Never contributes to the flag below.
    * `flagged_as_spot_like` -- the dip may be rotational modulation with no occulting body.
      Requires ALL of: a usable rotation characterization (`rotation_is_usable`, which is
      explicitly not a FAP test); a sharp, isolated periodogram peak (`rotation_peak_contrast`,
      which is what rules out a Lomb-Scargle peak fitted to red noise); a dip wide enough to be
      a rotation-carried feature
      (`duration / P_rot >= MIN_DIP_ROTATION_DUTY`); a depth the star's own modulation could
      plausibly produce (`depth <= MAX_DEPTH_AMPLITUDE_RATIO * amplitude`); and an epoch falling
      within `MAX_PHASE_OFFSET_FROM_MINIMUM` of the rotational brightness minimum, i.e. when the
      dominant spot group faces the observer.

    API NOTE: `RotationCharacterization` carries the search ceiling but not the search FLOOR, so
    the peak-contrast recomputation here re-derives the periodogram with
    `rotation.period_search_max_days` and the DEFAULT `min_period_days`. A caller who passed a
    non-default `min_period_days` to `characterize_rotation` should call `rotation_peak_contrast`
    itself with the matching bounds and interpret the result alongside this one.

    The ingress/egress `asymmetry_score` is SUPPORTING detail only, never a flagging driver, and
    is suppressed (NaN, with `gap_aware_asymmetry_caveat=True`) whenever either shoulder's
    cadence coverage is gapped -- the majority case in this project's data (~70-74% of injected
    transit windows overlap a quality-mask gap, PRs #110-#115). A gap-induced apparent asymmetry
    can therefore never produce `flagged_as_spot_like=True`.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    finite = _finite_mask(time, flux)
    y, _ = _relative_flux(flux)

    epoch = float(candidate.epoch_btjd)
    duration = float(candidate.duration_days)
    half = duration / 2.0
    cadence = _median_cadence(time)

    notes: list[str] = []

    # --- local baseline and measured depth ---------------------------------------------------
    in_transit = finite & (np.abs(time - epoch) <= half)
    local_oot = finite & (np.abs(time - epoch) > half) & (np.abs(time - epoch) <= 1.5 * duration)
    if int(np.count_nonzero(local_oot)) < 3:
        local_oot = finite & (np.abs(time - epoch) > half)
    baseline_level = float(np.median(y[local_oot])) if np.any(local_oot) else 0.0
    noise = _point_to_point_noise(y[local_oot]) if np.any(local_oot) else 0.0
    noise_ppm = noise * 1e6

    if np.any(in_transit):
        depth_ppm = (baseline_level - float(np.mean(y[in_transit]))) * 1e6
    elif candidate.depth_ppm is not None:
        depth_ppm = float(candidate.depth_ppm)
    else:
        depth_ppm = float("nan")

    # --- gap-aware ingress/egress asymmetry --------------------------------------------------
    ingress_gapped = _side_is_gapped(time, finite, epoch - half, epoch, cadence)
    egress_gapped = _side_is_gapped(time, finite, epoch, epoch + half, cadence)
    gap_caveat = bool(ingress_gapped or egress_gapped)

    if gap_caveat:
        asymmetry_score = float("nan")
        which = (
            "ingress and egress"
            if (ingress_gapped and egress_gapped)
            else ("ingress" if ingress_gapped else "egress")
        )
        notes.append(
            f"asymmetry NOT computed: {which} cadence coverage is gapped, so an "
            "ingress-vs-egress depth comparison would measure the gap, not the transit shape "
            "(~70-74% of transit windows in this project's single-sector data overlap a "
            "quality-mask gap; see PRs #110-#115). Flagging fell back to the rotation criteria "
            "alone."
        )
    else:
        ingress = finite & (time >= epoch - half) & (time < epoch)
        egress = finite & (time > epoch) & (time <= epoch + half)
        d_in = baseline_level - float(np.mean(y[ingress]))
        d_eg = baseline_level - float(np.mean(y[egress]))
        total = d_in + d_eg
        asymmetry_score = abs(d_in - d_eg) / total if total > 0 else 0.0
        notes.append(
            f"ingress/egress asymmetry {asymmetry_score:.3f} (both shoulders fully sampled); "
            "supporting detail only -- asymmetry alone never sets the spot-like flag."
        )

    # --- in-transit spot-crossing bump (interpretation #1) -----------------------------------
    has_bump = _detect_in_transit_bump(time, y, finite, epoch, duration, noise)
    if has_bump:
        notes.append(
            "in-transit brightening bump detected: consistent with the occulting body crossing a "
            "starspot (K2-25, David et al. 2019, arXiv:1912.05552; TOI-3884b, Almenara et al. "
            "2022, arXiv:2302.04757; Libby-Roberts et al. 2023). Both are CONFIRMED planets -- "
            "this is evidence FOR a real occulter and deliberately does NOT contribute to "
            "flagged_as_spot_like."
        )

    # --- rotation-phase correlation (interpretation #2) --------------------------------------
    usable, usable_reason = rotation_is_usable(rotation, noise_ppm)
    notes.append(f"rotation: {usable_reason}")

    phase_at_dip: float | None = None
    flagged = False

    if rotation.period_days is not None and rotation.period_days > 0:
        period = rotation.period_days
        oot_for_phase = finite & (np.abs(time - epoch) > half)
        _, epoch_of_min = _fit_sinusoid_at_period(time[oot_for_phase], y[oot_for_phase], period)
        if np.isfinite(epoch_of_min):
            phase_at_dip = float(((epoch - epoch_of_min) / period) % 1.0)

        contrast = rotation_peak_contrast(
            time,
            flux,
            [(epoch - 1.5 * duration, epoch + 1.5 * duration)],
            max_period_days=rotation.period_search_max_days,
        )
        sharp = contrast >= MIN_PEAK_CONTRAST
        notes.append(
            f"periodogram peak contrast {contrast:.0f}x its local continuum "
            f"(>= {MIN_PEAK_CONTRAST:.0f} required: {'yes' if sharp else 'no'}) -- a broad peak "
            "is the top of a red-noise hump, not a coherent rotation signal"
        )
        usable = usable and sharp

    if usable and phase_at_dip is not None:
        period = float(rotation.period_days)  # not None: usable implies a recovered period
        duty = duration / period
        duty_ok = duty >= MIN_DIP_ROTATION_DUTY
        depth_ok = np.isfinite(depth_ppm) and depth_ppm <= (
            MAX_DEPTH_AMPLITUDE_RATIO * rotation.amplitude_ppm
        )
        phase_offset = min(phase_at_dip, 1.0 - phase_at_dip)
        phase_ok = phase_offset <= MAX_PHASE_OFFSET_FROM_MINIMUM

        notes.append(
            f"dip/rotation duty {duty:.3f} (>= {MIN_DIP_ROTATION_DUTY} required: "
            f"{'yes' if duty_ok else 'no'}); depth {depth_ppm:.0f} ppm vs modulation amplitude "
            f"{rotation.amplitude_ppm:.0f} ppm (<= {MAX_DEPTH_AMPLITUDE_RATIO:g}x required: "
            f"{'yes' if depth_ok else 'no'}); phase {phase_at_dip:.3f} is {phase_offset:.3f} from "
            f"the rotational brightness minimum (<= {MAX_PHASE_OFFSET_FROM_MINIMUM} required: "
            f"{'yes' if phase_ok else 'no'})"
        )
        flagged = bool(duty_ok and depth_ok and phase_ok)

    if flagged:
        notes.append(
            "FLAGGED spot-like: the dip's timescale, depth and rotational phase are all "
            "consistent with a spot group carried across the disk by rotation rather than an "
            "occulting body. For an N=1 candidate there is no phase-folding available to break "
            "this degeneracy."
        )
    else:
        notes.append("NOT flagged spot-like on the rotation-consistency criteria.")

    notes.append(SINGLE_BAND_CAVEAT)

    return SpotCrossingCheckResult(
        rotation=rotation,
        phase_at_dip=phase_at_dip,
        asymmetry_score=asymmetry_score,
        has_in_transit_spot_bump=has_bump,
        flagged_as_spot_like=flagged,
        reason=" | ".join(notes),
        gap_aware_asymmetry_caveat=gap_caveat,
    )

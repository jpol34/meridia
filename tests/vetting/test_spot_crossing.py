"""Tests for `meridia.vetting.spot_crossing` (roadmap item 6.0.3, spot-crossing half).

Every fixture is synthetic, seeded, and fully local -- no network, no MAST, no cached data.

Three of these tests exist specifically to pin failure modes an adversarial plan review flagged:
`test_in_transit_bump_is_not_a_false_positive_flag` (don't conflate the two spot interpretations),
`test_gap_induced_asymmetry_does_not_flag` (don't let a quality-mask gap masquerade as
asymmetry), and `test_red_noise_with_low_fap_is_not_usable_rotation` (don't gate significance on
an analytic FAP that red noise makes permanently open).
"""

from __future__ import annotations

import numpy as np
import pytest

from meridia.detectors.base import Candidate
from meridia.injection.inject import InjectionParams, inject_transit
from meridia.vetting.spot_crossing import (
    MIN_AMPLITUDE_NOISE_RATIO,
    MIN_PEAK_CONTRAST,
    SINGLE_BAND_CAVEAT,
    characterize_rotation,
    check_spot_crossing_consistency,
    rotation_is_usable,
    rotation_peak_contrast,
)

CADENCE_DAYS = 2.0 / 60.0 / 24.0  # TESS 2-minute cadence
BASELINE_DAYS = 8.0
T_START = 1000.0


def _time_grid(baseline_days: float = BASELINE_DAYS, cadence: float = CADENCE_DAYS) -> np.ndarray:
    return T_START + np.arange(0.0, baseline_days, cadence)


def _white(rng: np.random.Generator, n: int, sigma_ppm: float) -> np.ndarray:
    return rng.normal(0.0, sigma_ppm * 1e-6, size=n)


def _candidate(epoch: float, duration: float, depth_ppm: float) -> Candidate:
    # period_days is nominal only: an N=1 monotransit has no measured period, and nothing in
    # spot_crossing.py reads it.
    return Candidate(
        period_days=10.0,
        epoch_btjd=epoch,
        duration_days=duration,
        depth_ppm=depth_ppm,
        score=1.0,
        rank=1,
    )


def _windows(epoch: float, duration: float, pad: float = 1.5) -> list[tuple[float, float]]:
    half = pad * duration
    return [(epoch - half, epoch + half)]


def _clean_transit_curve(
    sigma_ppm: float = 200.0,
    rp_rs: float = 0.055,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, Candidate]:
    """batman transit on a flat, white-noise baseline. Duration ~0.1 d."""
    rng = np.random.default_rng(seed)
    time = _time_grid()
    epoch = T_START + BASELINE_DAYS / 2.0
    params = InjectionParams(
        period_days=10.0,
        rp_rs=rp_rs,
        t0_btjd=epoch,
        inclination_deg=90.0,
        a_rs=25.0,
        limb_dark_coeffs=(0.3, 0.2),
    )
    flux = inject_transit(time, np.ones_like(time), params)
    flux = flux + _white(rng, time.size, sigma_ppm)
    # T14 for b=0: (P/pi) * asin((1+rp_rs)/a_rs)
    duration = (10.0 / np.pi) * np.arcsin((1.0 + rp_rs) / 25.0)
    return time, flux, _candidate(epoch, duration, rp_rs**2 * 1e6)


# --- 1. Clean symmetric transit, no rotation -------------------------------------------------


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_clean_transit_without_rotation_is_not_flagged(seed: int):
    time, flux, cand = _clean_transit_curve(seed=seed)
    rot = characterize_rotation(time, flux, _windows(cand.epoch_btjd, cand.duration_days))
    result = check_spot_crossing_consistency(time, flux, cand, rot)

    assert result.flagged_as_spot_like is False
    assert result.has_in_transit_spot_bump is False
    assert result.gap_aware_asymmetry_caveat is False
    # A flat baseline yields no usable rotation whatever the periodogram's argmax happens to be.
    usable, _ = rotation_is_usable(rot, 200.0)
    assert usable is False
    # Symmetric transit, fully sampled -> a small asymmetry score, not a NaN.
    assert np.isfinite(result.asymmetry_score)
    assert result.asymmetry_score < 0.15


# --- 2. Fast rotator whose spot feature is a realistic transit-mimic --------------------------


def _fast_rotator_curve(
    p_rot: float = 0.6,
    mod_amp_ppm: float = 3000.0,
    dip_depth_ppm: float = 4000.0,
    dip_duration: float = 0.08,
    sigma_ppm: float = 300.0,
    seed: int = 23,
) -> tuple[np.ndarray, np.ndarray, Candidate]:
    """A ~0.6 d rotator with an asymmetric dip sitting at the rotational brightness minimum.

    Fast rotation is the ONLY regime where a rotation-driven feature is plausibly mistakable for
    a transit: the width of a rotation-carried spot feature scales with P_rot, so a multi-day
    rotator produces a ~day-wide dip that looks nothing like an hours-long transit. At
    P_rot ~ 0.6 d a spot feature is naturally transit-duration-scale.
    """
    rng = np.random.default_rng(seed)
    time = _time_grid()
    # Modulation minimum (spot group facing us) is placed mid-baseline; the dip sits on it.
    epoch = T_START + BASELINE_DAYS / 2.0
    phase = 2.0 * np.pi * (time - epoch) / p_rot
    # cos(phase) is +1 at t == epoch, so -cos puts the MINIMUM exactly at the epoch.
    flux = 1.0 - mod_amp_ppm * 1e-6 * np.cos(phase)

    # Asymmetric dip: slow decline, sharp recovery (a spot rotating onto/off the limb).
    u = (time - epoch) / dip_duration  # -0.5 .. +0.5 across the feature
    shape = np.zeros_like(time)
    lead = (u >= -0.5) & (u <= 0.15)
    trail = (u > 0.15) & (u <= 0.5)
    shape[lead] = (u[lead] + 0.5) / 0.65
    shape[trail] = (0.5 - u[trail]) / 0.35
    flux = flux - dip_depth_ppm * 1e-6 * shape
    flux = flux + _white(rng, time.size, sigma_ppm)
    return time, flux, _candidate(epoch, dip_duration, dip_depth_ppm)


@pytest.mark.parametrize("seed", [23, 24, 25])
def test_fast_rotator_asymmetric_dip_is_flagged_spot_like(seed: int):
    time, flux, cand = _fast_rotator_curve(seed=seed)
    rot = characterize_rotation(time, flux, _windows(cand.epoch_btjd, cand.duration_days))

    assert rot.period_days is not None
    assert rot.period_days == pytest.approx(0.6, rel=0.05)
    usable, why = rotation_is_usable(rot, 300.0)
    assert usable is True, why
    # Guards the inverse error of the red-noise test: a peak-contrast gate that rejected
    # everything would make this module unable to ever flag a genuine rotator.
    contrast = rotation_peak_contrast(time, flux, _windows(cand.epoch_btjd, cand.duration_days))
    assert contrast >= MIN_PEAK_CONTRAST

    result = check_spot_crossing_consistency(time, flux, cand, rot)
    assert result.flagged_as_spot_like is True, result.reason
    assert result.phase_at_dip is not None
    # The dip sits on the rotational brightness minimum (phase 0, i.e. near 0 or near 1).
    assert min(result.phase_at_dip, 1.0 - result.phase_at_dip) < 0.15


# --- 3. In-transit spot-crossing bump: real planet, NOT a false positive ----------------------


@pytest.mark.parametrize("seed", [31, 32, 33])
def test_in_transit_bump_is_not_a_false_positive_flag(seed: int):
    """K2-25 / TOI-3884b style. A bug that ORs the two interpretations together fails here."""
    time, flux, cand = _clean_transit_curve(sigma_ppm=150.0, seed=seed)
    # Brief off-center brightening inside the dip: the planet crossing a dark starspot.
    bump_center = cand.epoch_btjd + 0.15 * cand.duration_days
    bump_width = 0.10 * cand.duration_days
    bump = 1500e-6 * np.exp(-0.5 * ((time - bump_center) / bump_width) ** 2)
    flux = flux + bump

    rot = characterize_rotation(time, flux, _windows(cand.epoch_btjd, cand.duration_days))
    result = check_spot_crossing_consistency(time, flux, cand, rot)

    assert result.has_in_transit_spot_bump is True, result.reason
    assert result.flagged_as_spot_like is False, result.reason


# --- 4. Gap-induced apparent asymmetry must not drive a flag ----------------------------------


@pytest.mark.parametrize("removal", ["delete", "nan"])
def test_gap_induced_asymmetry_does_not_flag(removal: str):
    """~70-74% of this project's transit windows overlap a quality-mask gap (PRs #110-#115).

    A genuinely symmetric transit with its ingress cadences missing must not read as spot-like.
    """
    time, flux, cand = _clean_transit_curve(seed=41)
    half = cand.duration_days / 2.0
    ingress = (time >= cand.epoch_btjd - half) & (time < cand.epoch_btjd)

    if removal == "delete":
        keep = ~ingress
        time, flux = time[keep], flux[keep]
    else:
        flux = flux.copy()
        flux[ingress] = np.nan

    rot = characterize_rotation(time, flux, _windows(cand.epoch_btjd, cand.duration_days))
    result = check_spot_crossing_consistency(time, flux, cand, rot)

    assert result.gap_aware_asymmetry_caveat is True
    assert np.isnan(result.asymmetry_score)
    assert result.flagged_as_spot_like is False, result.reason
    assert "gapped" in result.reason


def test_fully_sampled_transit_does_not_raise_the_gap_caveat():
    """Guards the inverse error: a caveat that is always True would trivially pass test 4."""
    time, flux, cand = _clean_transit_curve(seed=42)
    rot = characterize_rotation(time, flux, _windows(cand.epoch_btjd, cand.duration_days))
    result = check_spot_crossing_consistency(time, flux, cand, rot)
    assert result.gap_aware_asymmetry_caveat is False


# --- 5. FAP robustness: red noise gives a tiny FAP but no usable rotation ---------------------


def _red_noise_curve(seed: int = 53) -> tuple[np.ndarray, np.ndarray, Candidate]:
    """Slow polynomial trend + AR(1) correlated noise + white noise. NO periodic rotation."""
    rng = np.random.default_rng(seed)
    time = _time_grid()
    x = (time - time[0]) / BASELINE_DAYS

    trend = 4000e-6 * (0.6 * x**3 - 1.1 * x**2 + 0.5 * x)

    phi = 0.995
    innovation = rng.normal(0.0, 120e-6, size=time.size)
    ar = np.empty_like(innovation)
    ar[0] = innovation[0]
    for i in range(1, ar.size):
        ar[i] = phi * ar[i - 1] + innovation[i]

    flux = 1.0 + trend + ar + _white(rng, time.size, 150.0)
    epoch = T_START + BASELINE_DAYS / 2.0
    return time, flux, _candidate(epoch, 0.08, 2000.0)


@pytest.mark.parametrize("seed", [53, 54, 55])
def test_red_noise_with_low_fap_is_not_usable_rotation(seed: int):
    time, flux, cand = _red_noise_curve(seed=seed)
    windows = _windows(cand.epoch_btjd, cand.duration_days)
    rot = characterize_rotation(time, flux, windows)

    # The point of the test: the analytic FAP is essentially zero on pure correlated noise, so a
    # `FAP < 0.01` gate would have been wide open here.
    assert rot.false_alarm_probability < 0.01
    # And red noise really does hand back a superficially plausible peak -- a large amplitude at
    # a period well inside the baseline. Amplitude/period bounds alone would NOT have caught it,
    # which is exactly why the coherence criterion exists.
    assert rot.period_days is not None
    assert rot.amplitude_ppm > MIN_AMPLITUDE_NOISE_RATIO * 150.0

    contrast = rotation_peak_contrast(time, flux, windows)
    assert contrast < MIN_PEAK_CONTRAST, (
        f"red-noise peak looked sharp and isolated (contrast {contrast:.0f}); the non-FAP gating "
        "is not discriminating"
    )

    result = check_spot_crossing_consistency(time, flux, cand, rot)
    assert result.flagged_as_spot_like is False, result.reason
    assert "peak contrast" in result.reason


def test_rotation_usability_rejects_noise_level_amplitude():
    """Direct unit check of the amplitude arm of the non-FAP gate."""
    time, flux, cand = _fast_rotator_curve(mod_amp_ppm=3000.0)
    rot = characterize_rotation(time, flux, _windows(cand.epoch_btjd, cand.duration_days))
    assert rotation_is_usable(rot, 300.0)[0] is True
    # Same characterization, but the star is far noisier than its modulation.
    too_noisy = rot.amplitude_ppm / (MIN_AMPLITUDE_NOISE_RATIO * 0.5)
    assert rotation_is_usable(rot, too_noisy)[0] is False


# --- 6. max_period_days is derived from the actual baseline ----------------------------------


@pytest.mark.parametrize("baseline_days", [4.0, 8.0, 27.0])
def test_max_period_search_scales_with_input_baseline(baseline_days: float):
    rng = np.random.default_rng(7)
    time = _time_grid(baseline_days=baseline_days)
    flux = 1.0 + _white(rng, time.size, 200.0)
    rot = characterize_rotation(time, flux, [])

    observed_baseline = float(time.max() - time.min())
    assert rot.period_search_max_days == pytest.approx(observed_baseline / 2.0, rel=1e-9)
    if rot.period_days is not None:
        assert rot.period_days <= rot.period_search_max_days * (1.0 + 1e-9)


def test_explicit_max_period_overrides_the_baseline_default():
    rng = np.random.default_rng(8)
    time = _time_grid(baseline_days=20.0)
    flux = 1.0 + _white(rng, time.size, 200.0)
    rot = characterize_rotation(time, flux, [], max_period_days=3.0)
    assert rot.period_search_max_days == pytest.approx(3.0)


# --- 7. Single-band caveat present in every result -------------------------------------------


def test_single_band_caveat_is_present_in_every_result():
    cases = [
        _clean_transit_curve(),
        _fast_rotator_curve(),
        _red_noise_curve(),
    ]
    for time, flux, cand in cases:
        rot = characterize_rotation(time, flux, _windows(cand.epoch_btjd, cand.duration_days))
        result = check_spot_crossing_consistency(time, flux, cand, rot)
        assert SINGLE_BAND_CAVEAT in result.reason
        assert "single-band" in result.reason.lower()

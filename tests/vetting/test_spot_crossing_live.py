"""Opt-in live validation of `meridia.vetting.spot_crossing` against a REAL, well-documented
active/spotted TESS target (roadmap 6.0.3b). Makes a real, unbilled MAST/lightkurve download.

Runs only when `MERIDIA_LIVE_NETWORK_TESTS=1` (see `test_fpp_live.py`'s module docstring for the
opt-in convention and `pyproject.toml`'s `live_network` marker).

TARGET: AU Mic (TIC 441420236) -- a young, rapidly-rotating, heavily-spotted M dwarf with two
confirmed transiting planets (AU Mic b/c). Chosen because its rotation period is independently,
precisely known from the literature (~4.85 d; e.g. Plavchan et al. 2020, Martioli et al. 2021) --
a real ground-truth number this check can be scored against, unlike a synthetic fixture. Not part
of `datasets/real_planets.json` (multi-sector / out of this project's single-sector regime), used
here purely as a real rotation/spot-activity validation target.

REAL RESULT FROM THIS SUITE'S LAST RUN (2026-09-10, live TESS sector, 17687 points/27.1d
baseline): `characterize_rotation` recovered P=4.839 d (literature ~4.85 d -- a ~0.2% match),
amplitude 16803 ppm at 53.8x the photometric noise floor (`rotation_is_usable` -> True on the
amplitude/period criteria). BUT the periodogram peak contrast came back ~39x its local continuum,
BELOW `MIN_PEAK_CONTRAST=100` (calibrated in `spot_crossing.py` from synthetic AR(1) fixtures,
where it landed 2 orders of magnitude clear at ~5000x for a genuine sinusoidal rotator). This is a
genuine, real-data-confirmed instance of the exact risk `rotation_peak_contrast`'s own docstring
flags: "real stellar rotation is only quasi-periodic... this threshold deserves recalibration
against real light curves before it gates anything in production." Even AU Mic -- one of the most
strongly and cleanly spot-modulated stars known -- does not clear the synthetic-calibrated
contrast bar on one real single-sector TESS light curve. Not fixed here: `spot_crossing.py` is
explicitly standalone/unconsumed library code (see `meridia.vetting.__init__`), the module already
discloses this exact risk, and recalibrating a global threshold from a single real target would be
overfitting to n=1 -- flagged instead as a concrete, quantified follow-up for whoever next widens
real-target validation coverage (the failure mode is conservative: it makes the check MORE likely
to report "rotation not usable", never a false spot-like flag).

Because of that finding, the assertions below check the parts that DID validate cleanly (period
recovery accuracy, amplitude/noise significance, and that a rotation-inconsistent arbitrary dip is
correctly NOT flagged) rather than asserting `rotation_is_usable`'s full (period+amplitude+peak-
contrast) gate passes end-to-end on this target -- that would pin a known-miscalibrated threshold
as if it were verified, the opposite of honest validation.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from meridia.data.download import DownloadError, NoDataFoundError, download_light_curve
from meridia.detectors.base import Candidate
from meridia.vetting.spot_crossing import (
    MIN_PEAK_CONTRAST,
    characterize_rotation,
    check_spot_crossing_consistency,
    rotation_peak_contrast,
)

AU_MIC_TIC_ID = "441420236"
AU_MIC_LITERATURE_ROTATION_PERIOD_DAYS = 4.85


def _require_opt_in():
    if os.environ.get("MERIDIA_LIVE_NETWORK_TESTS") != "1":
        pytest.skip("live MAST download not opted in (set MERIDIA_LIVE_NETWORK_TESTS=1)")


@pytest.fixture(scope="module")
def au_mic_light_curve(tmp_path_factory):
    _require_opt_in()
    cache_dir = tmp_path_factory.mktemp("au_mic_cache")
    try:
        lc, _entry = download_light_curve(AU_MIC_TIC_ID, cache_dir)
    except (DownloadError, NoDataFoundError) as exc:
        pytest.skip(f"AU Mic download failed (transient MAST issue?): {exc}")
    lc = lc.remove_nans()
    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)
    assert time.size > 1000, "sanity: AU Mic's real light curve should have thousands of points"
    return time, flux


@pytest.mark.live_network
def test_characterize_rotation_recovers_au_mics_known_literature_period(au_mic_light_curve):
    time, flux = au_mic_light_curve
    rotation = characterize_rotation(time, flux, candidate_windows=[])
    assert rotation.period_days is not None
    relative_error = abs(rotation.period_days - AU_MIC_LITERATURE_ROTATION_PERIOD_DAYS) / (
        AU_MIC_LITERATURE_ROTATION_PERIOD_DAYS
    )
    assert relative_error < 0.05, (
        f"recovered rotation period {rotation.period_days:.3f}d is more than 5% off AU Mic's "
        f"known literature period {AU_MIC_LITERATURE_ROTATION_PERIOD_DAYS}d"
    )


@pytest.mark.live_network
def test_au_mics_rotation_amplitude_clears_the_noise_floor_by_a_wide_margin(au_mic_light_curve):
    """AU Mic's spot modulation is enormous (tens of thousands of ppm) -- the amplitude/noise gate
    of `rotation_is_usable` should clear with real margin to spare, confirming that half of the
    usability gate genuinely works on real data (see module docstring for the OTHER half, the
    peak-contrast gate, which does not currently clear on this target)."""
    time, flux = au_mic_light_curve
    rotation = characterize_rotation(time, flux, candidate_windows=[])
    from meridia.vetting.spot_crossing import _point_to_point_noise, _relative_flux

    y, _ = _relative_flux(flux)
    noise_ppm = _point_to_point_noise(y) * 1e6
    assert rotation.amplitude_ppm > 10.0 * noise_ppm


@pytest.mark.live_network
def test_peak_contrast_gate_is_the_known_real_data_gap_not_a_crash(au_mic_light_curve):
    """Documents (rather than hides) the real finding described in this module's docstring: on
    real AU Mic data, `rotation_peak_contrast` comes back well above 1 (a real, coherent peak
    clearly exists) but currently below `MIN_PEAK_CONTRAST` -- so `rotation_is_usable` combined
    with the peak-contrast check reports "not usable" on real data for a star whose rotation is
    about as textbook-clean as they come. This is the disclosed synthetic-vs-real calibration gap,
    pinned here so a future recalibration of `MIN_PEAK_CONTRAST` is a deliberate, reviewed change
    rather than a silent behavior shift."""
    time, flux = au_mic_light_curve
    contrast = rotation_peak_contrast(time, flux, candidate_windows=[])
    assert contrast > 5.0, "expected a real, non-trivial periodogram peak on AU Mic"
    assert contrast < MIN_PEAK_CONTRAST, (
        "if this now clears MIN_PEAK_CONTRAST, the real-vs-synthetic calibration gap documented "
        "in this file's module docstring may have closed -- worth a deliberate follow-up to "
        "reconsider whether spot_crossing.py's threshold should be revisited, not a silent pass"
    )


@pytest.mark.live_network
def test_arbitrary_dip_on_a_real_active_star_is_not_falsely_flagged_spot_like(au_mic_light_curve):
    """An arbitrary (not phase-aligned to any real spot minimum) synthetic dip placed on AU Mic's
    real out-of-transit variability must NOT be flagged spot-like -- confirms the check doesn't
    over-flag on a genuinely active, high-amplitude real star just because strong rotation is
    present. (Under-flagging due to the peak-contrast gap above means this check is currently
    conservative on AU Mic-like targets, never the reverse.)"""
    time, flux = au_mic_light_curve
    rotation = characterize_rotation(time, flux, candidate_windows=[])
    epoch = float(time.min() + 0.5 * (time.max() - time.min()))
    candidate = Candidate(
        period_days=8.46, epoch_btjd=epoch, duration_days=0.1, depth_ppm=2000.0, score=1.0, rank=1
    )
    result = check_spot_crossing_consistency(time, flux, candidate, rotation)
    assert result.flagged_as_spot_like is False
    assert result.has_in_transit_spot_bump is False

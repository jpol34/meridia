from __future__ import annotations

import pytest

from meridia.data.real_planet_set import Cadence, RealPlanetStar
from meridia.evaluation.recovery import (
    RealRecoveryStatus,
    RecoveryStatus,
    classify_real_recovery,
    classify_recovery,
)


@pytest.mark.parametrize(
    "recovered,expected",
    [
        (3.5, RecoveryStatus.EXACT),
        (3.501, RecoveryStatus.EXACT),
        (7.0, RecoveryStatus.HARMONIC),  # 2x
        (1.75, RecoveryStatus.HARMONIC),  # 0.5x
        (10.5, RecoveryStatus.HARMONIC),  # 3x
        (9.99, RecoveryStatus.NOT_RECOVERED),
    ],
)
def test_classify_recovery(recovered, expected):
    assert classify_recovery(true_period_days=3.5, recovered_period_days=recovered) == expected


# ---------------------------------------------------------------------------- classify_real_recovery
# Phase 5.1-C (docs/ROADMAP.md): epoch-window check layered on top of classify_recovery's existing
# harmonic-tolerant period check.


def _toi_star(
    period_days: float = 3.5, epoch_btjd: float = 1500.0, duration_hours: float = 2.4
) -> RealPlanetStar:
    return RealPlanetStar(
        tic_id="123456",
        toi_id="TOI-1234.01",
        period_days=period_days,
        epoch_btjd=epoch_btjd,
        duration_hours=duration_hours,
        depth_ppm=1200.0,
        n_observed_events=5,
        cadence=Cadence.TWO_MINUTE,
    )


def test_classify_real_recovery_exact_match_passes():
    star = _toi_star()
    # A later observed cycle (epoch + 11 periods) is still "the same transit" once folded.
    recovered_epoch = star.epoch_btjd + 11 * star.period_days
    status = classify_real_recovery(star, star.period_days, recovered_epoch)
    assert status == RealRecoveryStatus.EXACT


def test_classify_real_recovery_harmonic_alias_with_correct_epoch_passes():
    star = _toi_star()
    recovered_period = star.period_days * 2  # a 2x harmonic alias
    recovered_epoch = star.epoch_btjd + 4 * star.period_days
    status = classify_real_recovery(star, recovered_period, recovered_epoch)
    assert status == RealRecoveryStatus.HARMONIC


def test_classify_real_recovery_correct_period_wrong_epoch_fails():
    star = _toi_star()
    # Half a period out of phase -- as far from the true transit as folding allows.
    recovered_epoch = star.epoch_btjd + star.period_days / 2.0
    status = classify_real_recovery(star, star.period_days, recovered_epoch)
    assert status == RealRecoveryStatus.EPOCH_MISMATCH


def test_classify_real_recovery_wrong_period_entirely_fails():
    star = _toi_star()
    status = classify_real_recovery(star, star.period_days * 7.3, star.epoch_btjd)
    assert status == RealRecoveryStatus.NOT_RECOVERED


def test_classify_real_recovery_epoch_just_inside_tolerance_passes():
    star = _toi_star(duration_hours=2.4)
    tol_days = star.duration_hours / 24.0
    recovered_epoch = star.epoch_btjd + 0.9 * tol_days
    assert (
        classify_real_recovery(star, star.period_days, recovered_epoch) == RealRecoveryStatus.EXACT
    )


def test_classify_real_recovery_epoch_just_outside_tolerance_fails():
    star = _toi_star(duration_hours=2.4)
    tol_days = star.duration_hours / 24.0
    recovered_epoch = star.epoch_btjd + 1.5 * tol_days
    status = classify_real_recovery(star, star.period_days, recovered_epoch)
    assert status == RealRecoveryStatus.EPOCH_MISMATCH


def test_classify_real_recovery_applies_uniformly_regardless_of_event_count():
    # No N<=2 special case: a many-transit star (n_observed_events large) gets identical epoch
    # handling to a 2-event star -- classify_real_recovery never reads n_observed_events at all.
    many_events_star = _toi_star().model_copy(update={"n_observed_events": 40})
    recovered_epoch = many_events_star.epoch_btjd + many_events_star.period_days / 2.0
    status = classify_real_recovery(many_events_star, many_events_star.period_days, recovered_epoch)
    assert status == RealRecoveryStatus.EPOCH_MISMATCH

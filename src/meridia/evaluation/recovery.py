from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from meridia.data.real_planet_set import RealPlanetStar


class RecoveryStatus(str, Enum):
    EXACT = "exact"
    HARMONIC = "harmonic"
    NOT_RECOVERED = "not_recovered"


def classify_recovery(
    true_period_days: float,
    recovered_period_days: float,
    tolerance_frac: float = 0.01,
    max_harmonic: int = 4,
) -> RecoveryStatus:
    """Classify a recovered period against ground truth.

    EXACT: within `tolerance_frac` of the true period.
    HARMONIC: within `tolerance_frac` of true_period * n or true_period / n
        for an integer n in [2, max_harmonic].
    NOT_RECOVERED: neither of the above.
    """
    if true_period_days <= 0 or recovered_period_days <= 0:
        return RecoveryStatus.NOT_RECOVERED

    if _within_tolerance(recovered_period_days, true_period_days, tolerance_frac):
        return RecoveryStatus.EXACT

    for n in range(2, max_harmonic + 1):
        if _within_tolerance(recovered_period_days, true_period_days * n, tolerance_frac):
            return RecoveryStatus.HARMONIC
        if _within_tolerance(recovered_period_days, true_period_days / n, tolerance_frac):
            return RecoveryStatus.HARMONIC

    return RecoveryStatus.NOT_RECOVERED


def _within_tolerance(value: float, target: float, tolerance_frac: float) -> bool:
    return abs(value - target) / target < tolerance_frac


class RealRecoveryStatus(str, Enum):
    """Phase 5.1-C (docs/ROADMAP.md): the outcome of `classify_real_recovery` -- an explicit
    status enum rather than a bare bool, matching `evolution/champion_reeval.py::
    classify_reeval_gap`'s house style ("explicit status enum instead of silent NULL"). EXACT/
    HARMONIC mean "same recovery classification `classify_recovery` would give, AND the reported
    epoch checks out against the real TOI's true ephemeris". EPOCH_MISMATCH is a distinct failure
    mode from NOT_RECOVERED: the period matched (exactly or via an [2, max_harmonic] alias) but
    the reported epoch does not fold anywhere near the real transit -- i.e. the detector likely
    locked onto a different periodic signal (systematics, a different star's aliasing, a stray
    correlated-noise cadence) that merely happens to share a period with the real planet. Reporting
    this separately from NOT_RECOVERED lets 5.2's milestone report distinguish "found nothing at
    this period" from "found *something* periodic here, but not clearly this transit"."""

    EXACT = "exact"
    HARMONIC = "harmonic"
    EPOCH_MISMATCH = "epoch_mismatch"
    NOT_RECOVERED = "not_recovered"


# Statuses that count as a real recovery -- mirrors evolution/fitness.py's
# `_RECOVERED_STATUSES` convention (there: ("exact", "harmonic") against RecoveryStatus).
REAL_RECOVERED_STATUSES = (RealRecoveryStatus.EXACT, RealRecoveryStatus.HARMONIC)


def _folded_phase_offset_days(
    epoch_btjd: float, true_epoch_btjd: float, period_days: float
) -> float:
    """Signed offset (days) between `epoch_btjd` and the nearest transit cycle of
    `true_epoch_btjd`/`period_days`, folded into (-period/2, +period/2]. Zero means the two
    epochs land on exactly the same transit cycle; +/-period/2 is maximally out of phase.
    Handles the detector reporting any observed cycle (not just cycle 0) by construction, since
    folding modulo `period_days` is cycle-agnostic."""
    raw = (epoch_btjd - true_epoch_btjd) % period_days
    if raw > period_days / 2:
        raw -= period_days
    return raw


def classify_real_recovery(
    star: RealPlanetStar,
    recovered_period_days: float,
    recovered_epoch_btjd: float,
    tolerance_frac: float = 0.01,
    max_harmonic: int = 4,
    epoch_tolerance_days: float | None = None,
) -> RealRecoveryStatus:
    """Phase 5.1-C (docs/ROADMAP.md): score a detector's reported (period, epoch) against a real
    confirmed-TOI star's known ephemeris. WRAPS `classify_recovery`'s existing harmonic-tolerant
    period check -- does NOT reimplement period matching -- and adds an epoch-window check on top,
    applied uniformly across every observed-event count (the second adversarial review's
    correction: harmonic-period tolerance already existed generally, the only genuinely new thing
    here is epoch verification, and it is a real-data concern independent of event count -- there
    is no N<=2-only special case).

    Epoch check: always folds against `star.period_days` (the real, physical ephemeris), never
    against whatever harmonic-aliased period the detector happened to report -- the actual transit
    cycle recurs at the true period regardless of which period alias the detector's search landed
    on, so using the true period as the folding modulus is correct for both EXACT and HARMONIC
    period matches and needs no knowledge of which harmonic `n` classify_recovery internally
    matched. This is precisely why `classify_recovery`'s period logic did not need
    reimplementing: the period-alias search stays entirely inside `classify_recovery`, and this
    function only ever asks "does the reported epoch, folded on the TRUE period, land near the
    TRUE epoch" -- a question independent of which alias the reported period itself is.

    `epoch_tolerance_days`: defaults to `star.duration_hours / 24` (one full transit duration) --
    a reported epoch within one transit width of the true mid-transit time is treated as "this
    transit", accounting for a detector's own epoch-fit/detrending imprecision without being so
    loose that an unrelated periodic signal could pass by chance. Pass an explicit value to widen
    or tighten this window for a specific caller's needs."""
    period_status = classify_recovery(
        star.period_days, recovered_period_days, tolerance_frac, max_harmonic
    )
    if period_status == RecoveryStatus.NOT_RECOVERED:
        return RealRecoveryStatus.NOT_RECOVERED

    tolerance_days = (
        epoch_tolerance_days if epoch_tolerance_days is not None else (star.duration_hours / 24.0)
    )
    phase_offset_days = abs(
        _folded_phase_offset_days(recovered_epoch_btjd, star.epoch_btjd, star.period_days)
    )
    if phase_offset_days > tolerance_days:
        return RealRecoveryStatus.EPOCH_MISMATCH

    return (
        RealRecoveryStatus.EXACT
        if period_status == RecoveryStatus.EXACT
        else RealRecoveryStatus.HARMONIC
    )

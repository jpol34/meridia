from __future__ import annotations

from enum import Enum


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

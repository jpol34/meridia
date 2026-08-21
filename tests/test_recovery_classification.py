from __future__ import annotations

import pytest

from transitforge.evaluation.recovery import RecoveryStatus, classify_recovery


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

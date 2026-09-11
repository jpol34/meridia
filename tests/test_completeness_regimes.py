"""Tests for `evaluation/completeness_regimes.py` changes introduced by roadmap 6.0.8
(`wilson_interval`'s integer guard, `stratum_label_for`'s `int | float` widening). Existing
`wilson_interval`/`stratum_label_for` behavior is otherwise already covered by
`test_real_planet_recall.py` and `test_benchmark_n_mix.py`; this file is scoped to the two changes
6.0.8 actually made here."""

from __future__ import annotations

import pytest

from meridia.evaluation.completeness_regimes import (
    FEW_EVENT_LABEL,
    FEW_EVENT_MAX_N,
    MANY_EVENT_LABEL,
    stratum_label_for,
    wilson_interval,
)


def test_wilson_interval_rejects_non_integer_counts():
    """[roadmap 6.0.8 guard] Non-integer `successes`/`n` silently understate Wilson's variance --
    must fail loudly rather than silently miscalibrate."""
    with pytest.raises(ValueError):
        wilson_interval(2.5, 6)
    with pytest.raises(ValueError):
        wilson_interval(2, 6.0)
    with pytest.raises(ValueError):
        wilson_interval(2.0, 6.0)


def test_wilson_interval_rejects_bool_counts():
    """`bool` is an `int` subclass in Python but is never a meaningful successes/n count here."""
    with pytest.raises(ValueError):
        wilson_interval(True, 6)
    with pytest.raises(ValueError):
        wilson_interval(2, False)


def test_wilson_interval_still_accepts_plain_integers():
    assert wilson_interval(3, 6) is not None


def test_stratum_label_for_accepts_float_n_eff():
    """[roadmap 6.0.8] `gap_recall_impact.py` now calls this with a continuous N_eff, not just a
    raw int epoch count -- the boundary comparison must behave identically for floats."""
    assert stratum_label_for(float(FEW_EVENT_MAX_N)) == FEW_EVENT_LABEL
    assert stratum_label_for(FEW_EVENT_MAX_N + 0.5) == MANY_EVENT_LABEL
    assert stratum_label_for(0.0) == FEW_EVENT_LABEL
    assert stratum_label_for(1.9999) == FEW_EVENT_LABEL


def test_stratum_label_for_still_accepts_plain_int():
    assert stratum_label_for(FEW_EVENT_MAX_N) == FEW_EVENT_LABEL
    assert stratum_label_for(FEW_EVENT_MAX_N + 1) == MANY_EVENT_LABEL

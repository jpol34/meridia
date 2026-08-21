from __future__ import annotations

import pytest

from transitforge.data.splits import SplitName, SplitRatios, assign_split


def test_assign_split_is_deterministic():
    a = assign_split("123456", seed=42)
    b = assign_split("123456", seed=42)
    assert a == b


def test_assign_split_changes_with_seed():
    tic_ids = [str(i) for i in range(200)]
    splits_seed_1 = [assign_split(t, seed=1) for t in tic_ids]
    splits_seed_2 = [assign_split(t, seed=2) for t in tic_ids]
    assert splits_seed_1 != splits_seed_2


def test_assign_split_distribution_roughly_matches_ratios():
    tic_ids = [str(i) for i in range(5000)]
    ratios = SplitRatios(dev=0.5, validation=0.25, holdout=0.25)
    splits = [assign_split(t, seed=7, ratios=ratios) for t in tic_ids]

    n = len(splits)
    dev_frac = splits.count(SplitName.DEV) / n
    val_frac = splits.count(SplitName.VALIDATION) / n
    holdout_frac = splits.count(SplitName.HOLDOUT) / n

    assert dev_frac == pytest.approx(0.5, abs=0.03)
    assert val_frac == pytest.approx(0.25, abs=0.03)
    assert holdout_frac == pytest.approx(0.25, abs=0.03)


def test_split_ratios_must_sum_to_one():
    with pytest.raises(ValueError):
        SplitRatios(dev=0.5, validation=0.5, holdout=0.5)


def test_no_star_crosses_splits():
    tic_ids = [str(i) for i in range(1000)]
    dev = {t for t in tic_ids if assign_split(t, seed=3) == SplitName.DEV}
    val = {t for t in tic_ids if assign_split(t, seed=3) == SplitName.VALIDATION}
    holdout = {t for t in tic_ids if assign_split(t, seed=3) == SplitName.HOLDOUT}

    assert dev & val == set()
    assert dev & holdout == set()
    assert val & holdout == set()
    assert dev | val | holdout == set(tic_ids)

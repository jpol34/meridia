"""Tests for the threshold-matched fitness F(q) and behavioral signatures.

The synthetic detector ladder is the metric's falsifier (per the plan): four row sets with a
known quality ordering must come out ordered under F(q), and the score-blind detector -- same
recoveries as the BLS-like one but with uninformative scores -- must be separated from it ONLY
by the thresholded metric, never by unthresholded recall. That last property is the entire
reason F(q) exists.
"""

from __future__ import annotations

import pandas as pd
import pytest

from meridia.evaluation.baseline_benchmark import recall_by_case
from meridia.evolution.fitness import (
    ConcreteMiss,
    behavioral_signature,
    classify_miss,
    concrete_misses,
    control_score_summary,
    fitness,
    hamming_distance,
    item_universe_from_rows,
    matched_fpr_threshold,
    partial_auc,
    score_rows,
    thresholded_recall_by_case,
)
from meridia.evolution.funnel import recall_score_from_recall_by_case

STARS = [f"TIC{i}" for i in range(10)]
SEEDS = (42, 1042)


def _rows(
    status_by_case: dict[str, list[str]], signal_scores: list[float], control_scores: list[float]
) -> list[dict]:
    """Build a stage3-shaped row set (full funnel row shape, so legacy recall_by_case can also
    consume it): 10 stars x 2 seeds x (weak, moderate, control). Statuses for injected cases
    cycle through `status_by_case[case]` per star; scores cycle through the per-star score
    lists."""
    rows = []
    for star_idx, tic_id in enumerate(STARS):
        for seed in SEEDS:
            for case in ("weak", "moderate"):
                statuses = status_by_case[case]
                status = statuses[star_idx % len(statuses)]
                recovered = status in ("exact", "harmonic")
                score = signal_scores[star_idx % len(signal_scores)]
                rows.append(
                    {
                        "tic_id": tic_id,
                        "seed": seed,
                        "case": case,
                        "injected_rp_rs": 0.05,
                        "true_period_days": 3.5,
                        "recovered_period_days": 3.5 if recovered else None,
                        "status": status,
                        "top_score": score if recovered else score * 0.3,
                    }
                )
            rows.append(
                {
                    "tic_id": tic_id,
                    "seed": seed,
                    "case": "control",
                    "injected_rp_rs": None,
                    "true_period_days": None,
                    "recovered_period_days": None,
                    "status": None,
                    "top_score": control_scores[star_idx % len(control_scores)],
                }
            )
    return rows


def _oracle() -> list[dict]:
    return _rows(
        {"weak": ["exact"], "moderate": ["exact"]}, signal_scores=[100.0], control_scores=[1.0]
    )


def _bls_like() -> list[dict]:
    # Recovers all moderate, half of weak; clean score separation from controls.
    return _rows(
        {"weak": ["exact", "not_recovered"], "moderate": ["exact"]},
        signal_scores=[50.0],
        control_scores=[5.0],
    )


def _score_blind() -> list[dict]:
    # IDENTICAL recovery statuses to _bls_like, but the score distribution carries little
    # signal/noise information: a fifth of control curves outscore half the real detections, so
    # the matched-FPR threshold lands above the weaker half of the recovered rows.
    return _rows(
        {"weak": ["exact", "not_recovered"], "moderate": ["exact"]},
        signal_scores=[100.0, 40.0],
        control_scores=[30.0, 30.0, 30.0, 30.0, 90.0],
    )


def _random_detector() -> list[dict]:
    return _rows(
        {"weak": ["not_recovered"], "moderate": ["not_recovered", "not_recovered", "exact"]},
        signal_scores=[10.0],
        control_scores=[10.0],
    )


def test_synthetic_ladder_ordering():
    q = 0.1
    f_oracle = fitness(_oracle(), q)
    f_bls = fitness(_bls_like(), q)
    f_blind = fitness(_score_blind(), q)
    f_random = fitness(_random_detector(), q)
    assert f_oracle > f_bls > f_blind > f_random


def test_score_blind_separated_only_by_thresholding():
    """BLS-like and score-blind have byte-identical statuses -- legacy unthresholded recall_score
    cannot tell them apart; F(q) must."""
    bls_rows, blind_rows = _bls_like(), _score_blind()

    legacy_bls = recall_score_from_recall_by_case(recall_by_case(pd.DataFrame(bls_rows)))
    legacy_blind = recall_score_from_recall_by_case(recall_by_case(pd.DataFrame(blind_rows)))
    assert legacy_bls == legacy_blind

    assert fitness(bls_rows, 0.1) > fitness(blind_rows, 0.1)


def test_threshold_uses_higher_interpolation_and_null_is_neg_inf():
    rows = [
        {"tic_id": "T1", "seed": 1, "case": "control", "status": None, "top_score": None},
        {"tic_id": "T2", "seed": 1, "case": "control", "status": None, "top_score": 3.0},
        {"tic_id": "T3", "seed": 1, "case": "control", "status": None, "top_score": 7.0},
    ]
    # 90th percentile with "higher" interpolation over [-inf, 3, 7] -> 7 (conservative).
    assert matched_fpr_threshold(rows, 0.1) == 7.0
    # No control rows at all -> undefined, never silently unthresholded.
    assert (
        matched_fpr_threshold(
            [{"tic_id": "T1", "seed": 1, "case": "weak", "status": "exact", "top_score": 9.0}], 0.1
        )
        is None
    )


def test_partial_auc_perfect_separation_is_one():
    rows = [{"case": "control", "top_score": 1.0}] * 4 + [
        {"case": "weak", "status": "exact", "top_score": 10.0}
    ] * 4
    assert partial_auc(rows, 0.5) == 1.0


def test_partial_auc_never_recovered_is_zero_not_none():
    """Deliberately different from legacy false_positive_rate, which returned None here -- a
    candidate that never recovers anything has a real, comparable, worst-possible pAUC."""
    rows = [{"case": "control", "top_score": 1.0}] * 4 + [
        {"case": "weak", "status": "not_recovered", "top_score": 5.0}
    ] * 4
    assert partial_auc(rows, 0.5) == 0.0


def test_partial_auc_none_when_no_control_rows():
    rows = [{"case": "weak", "status": "exact", "top_score": 5.0}]
    assert partial_auc(rows, 0.1) is None


def test_partial_auc_none_when_no_injected_rows():
    rows = [{"case": "control", "top_score": 1.0}]
    assert partial_auc(rows, 0.1) is None


def test_partial_auc_controls_all_none_with_recovered_positives_is_one():
    rows = [{"case": "control", "top_score": None}] * 4 + [
        {"case": "weak", "status": "exact", "top_score": 5.0}
    ] * 4
    assert partial_auc(rows, 0.1) == 1.0


def test_partial_auc_invariant_to_monotone_score_transform():
    rows = [
        {"case": "control", "top_score": 1.0},
        {"case": "control", "top_score": 3.0},
        {"case": "control", "top_score": 6.0},
        {"case": "control", "top_score": 9.0},
        {"case": "weak", "status": "exact", "top_score": 4.0},
        {"case": "weak", "status": "exact", "top_score": 8.0},
        {"case": "moderate", "status": "not_recovered", "top_score": 2.0},
        {"case": "moderate", "status": "exact", "top_score": 20.0},
    ]
    transformed = [
        {**row, "top_score": row["top_score"] * 2.0 + 5.0} if row["top_score"] is not None else row
        for row in rows
    ]
    assert partial_auc(rows, 0.5) == partial_auc(transformed, 0.5)


def test_partial_auc_hand_computed_three_and_three():
    """3 controls [1, 5, 9], 3 positives: recovered at 10 and 6, one missed (-> -inf). q=1.0
    (full ROC) so the curve is checkable by hand: thresholds descending are 10, 9, 6, 5, 1, -inf.
    FPR/TPR at each (neg=[1,5,9], pos=[10,-inf,6]): t=10: FPR=0, TPR=1/3; t=9: FPR=1/3, TPR=1/3;
    t=6: FPR=1/3, TPR=2/3; t=5: FPR=2/3, TPR=2/3; t=1: FPR=1, TPR=2/3; t=-inf: FPR=1, TPR=1.
    With the prepended (0, 0) origin, the piecewise-constant-then-jump curve visits
    (0,0)->(0,1/3)->(1/3,1/3)->(1/3,2/3)->(2/3,2/3)->(1,2/3)->(1,1). Trapezoid area: the two
    nonzero-width segments at height 1/3 (width 1/3) and height 2/3 (width 2/3) give
    1/3*1/3 + 2/3*2/3 = 1/9 + 4/9 = 5/9. Normalized by q=1.0 -> 5/9."""
    rows = [
        {"case": "control", "top_score": 1.0},
        {"case": "control", "top_score": 5.0},
        {"case": "control", "top_score": 9.0},
        {"case": "weak", "status": "exact", "top_score": 10.0},
        {"case": "weak", "status": "not_recovered", "top_score": 2.0},
        {"case": "moderate", "status": "exact", "top_score": 6.0},
    ]
    assert partial_auc(rows, 1.0) == pytest.approx(5.0 / 9.0)


def test_recovery_requires_both_status_and_score():
    rows = [
        {"tic_id": "T1", "seed": 1, "case": "control", "status": None, "top_score": 10.0},
        # Recovered status but score below threshold -> not counted.
        {"tic_id": "T1", "seed": 1, "case": "weak", "status": "exact", "top_score": 5.0},
        # Score above threshold but wrong status -> not counted.
        {
            "tic_id": "T1",
            "seed": 1,
            "case": "moderate",
            "status": "not_recovered",
            "top_score": 20.0,
        },
        # Both -> counted.
        {"tic_id": "T2", "seed": 1, "case": "weak", "status": "harmonic", "top_score": 15.0},
    ]
    by_case = thresholded_recall_by_case(rows, 0.1)
    assert by_case["weak"]["recall"] == 0.5
    assert by_case["moderate"]["recall"] == 0.0


def test_signature_deterministic_and_missing_items_zero():
    rows = _bls_like()
    universe = item_universe_from_rows([rows])
    tau = matched_fpr_threshold(rows, 0.1)

    assert behavioral_signature(rows, tau, universe) == behavioral_signature(rows, tau, universe)

    # Dropping one recovered row flips exactly that bit (missing item = 0).
    recovered = next(r for r in rows if r["case"] == "weak" and r["status"] == "exact")
    partial = [r for r in rows if r is not recovered]
    sig_full = behavioral_signature(rows, tau, universe)
    sig_partial = behavioral_signature(partial, tau, universe)
    assert sig_full != sig_partial
    assert hamming_distance(sig_full, sig_partial) == 1


def test_identical_behavior_identical_signature():
    """Two candidates with the same thresholded outcomes cluster together regardless of score
    magnitudes -- signature is behavior, not code or raw scores."""
    q = 0.1
    a, b = _bls_like(), _bls_like()
    for row in b:  # same behavior, different score scale
        if row["top_score"] is not None:
            row["top_score"] *= 3.0
    universe = item_universe_from_rows([a, b])
    sig_a = behavioral_signature(a, matched_fpr_threshold(a, q), universe)
    sig_b = behavioral_signature(b, matched_fpr_threshold(b, q), universe)
    assert sig_a == sig_b


def test_score_rows_bundle():
    rows = _bls_like()
    universe = item_universe_from_rows([rows])
    scored = score_rows(rows, 0.1, universe)
    assert scored.fitness == fitness(rows, 0.1)
    assert scored.threshold == matched_fpr_threshold(rows, 0.1)
    assert scored.signature == behavioral_signature(rows, scored.threshold, universe)
    assert scored.recall_by_case == thresholded_recall_by_case(rows, 0.1)

    no_controls = [r for r in rows if r["case"] != "control"]
    empty = score_rows(no_controls, 0.1, universe)
    assert empty.fitness is None and empty.signature is None and empty.threshold is None


def _control_row(tic_id: str, seed: int, top_score: float | None) -> dict:
    return {
        "tic_id": tic_id,
        "seed": seed,
        "case": "control",
        "status": None,
        "top_score": top_score,
    }


def test_control_score_summary_none_when_no_control_rows():
    assert (
        control_score_summary(
            [{"tic_id": "a", "seed": 1, "case": "weak", "status": "exact", "top_score": 10.0}]
        )
        is None
    )


def test_control_score_summary_excludes_no_candidate_from_median_p90_max():
    """docs/phase1_plan_review.md section C: `control_scores` maps a null top_score (no
    candidate returned) to -inf; -inf must NOT leak into median/p90/max (it would corrupt them),
    and must instead be counted separately as `n_no_candidate`."""
    rows = [
        _control_row("a", 1, 8.0),
        _control_row("a", 2, 10.0),
        _control_row("a", 3, 12.0),
        _control_row("a", 4, None),  # no candidate -> -inf under control_scores
        _control_row("a", 5, None),  # no candidate -> -inf under control_scores
    ]
    summary = control_score_summary(rows)
    assert summary["n"] == 5
    assert summary["n_no_candidate"] == 2
    assert summary["median"] == pytest.approx(10.0)
    assert summary["max"] == pytest.approx(12.0)
    # p90 of [8, 10, 12] (finite scores only)
    import numpy as np

    assert summary["p90"] == pytest.approx(float(np.quantile([8.0, 10.0, 12.0], 0.9)))


def test_control_score_summary_all_no_candidate_has_none_stats():
    rows = [_control_row("a", 1, None), _control_row("a", 2, None)]
    summary = control_score_summary(rows)
    assert summary["n"] == 2
    assert summary["n_no_candidate"] == 2
    assert summary["median"] is None
    assert summary["p90"] is None
    assert summary["max"] is None


def test_control_score_summary_no_no_candidate_rows():
    rows = [_control_row("a", 1, 5.0), _control_row("a", 2, 7.0)]
    summary = control_score_summary(rows)
    assert summary["n"] == 2
    assert summary["n_no_candidate"] == 0
    assert summary["median"] == pytest.approx(6.0)


# --- Phase 1.1: classify_miss / concrete_misses -------------------------------------------------

_TAU = 10.0


def _miss_row(**overrides) -> dict:
    row = {
        "tic_id": "TIC1",
        "seed": 1,
        "case": "weak",
        "injected_rp_rs": 0.05,
        "true_period_days": 5.0,
        "recovered_period_days": None,
        "status": "not_recovered",
        "top_score": None,
    }
    row.update(overrides)
    return row


def test_classify_miss_crashed_marker_wins_regardless_of_score():
    row = _miss_row(crashed=True, status="not_recovered", top_score=None)
    assert classify_miss(row, _TAU) == "crashed"


def test_classify_miss_no_candidate_when_no_crashed_marker_and_no_score():
    row = _miss_row(status="not_recovered", top_score=None)
    assert classify_miss(row, _TAU) == "no_candidate"


def test_classify_miss_legacy_row_without_crashed_key_is_no_candidate():
    """Back-compat: rows persisted before this PR never carry a 'crashed' key at all -- must not
    be mistaken for a crash."""
    row = {
        "tic_id": "TIC1",
        "seed": 1,
        "case": "weak",
        "injected_rp_rs": 0.05,
        "true_period_days": 5.0,
        "recovered_period_days": None,
        "status": "not_recovered",
        "top_score": None,
    }
    assert "crashed" not in row
    assert classify_miss(row, _TAU) == "no_candidate"


def test_classify_miss_below_own_threshold():
    row = _miss_row(status="exact", top_score=5.0, recovered_period_days=5.0)
    assert classify_miss(row, _TAU) == "below_own_threshold"


def test_classify_miss_below_own_threshold_for_harmonic_status_too():
    row = _miss_row(status="harmonic", top_score=5.0, recovered_period_days=10.0)
    assert classify_miss(row, _TAU) == "below_own_threshold"


def test_classify_miss_wrong_period():
    row = _miss_row(status="not_recovered", top_score=15.0, recovered_period_days=0.83)
    assert classify_miss(row, _TAU) == "wrong_period"


def test_classify_miss_harmonic_ratio_row_is_wrong_period_not_a_separate_alias_kind():
    """docs/phase1_plan_review.md section C: harmonic_alias was dropped as a distinct MissKind --
    a recovered_period_days at 1.5x/2x true_period_days that classify_recovery did NOT accept as
    a harmonic still classifies as plain wrong_period (the ratio is visible via
    ConcreteMiss.period_ratio, not via a separate kind)."""
    row = _miss_row(
        status="not_recovered", top_score=15.0, true_period_days=5.0, recovered_period_days=7.5
    )  # 1.5x
    assert classify_miss(row, _TAU) == "wrong_period"
    row2x = _miss_row(
        status="not_recovered", top_score=15.0, true_period_days=5.0, recovered_period_days=10.0
    )  # 2x
    assert classify_miss(row2x, _TAU) == "wrong_period"


def test_classify_miss_none_when_genuinely_recovered_above_threshold():
    row = _miss_row(status="exact", top_score=15.0, recovered_period_days=5.0)
    assert classify_miss(row, _TAU) is None


def test_concrete_misses_stratifies_round_robin_most_actionable_first():
    rows = [
        _miss_row(tic_id="T-below", status="exact", top_score=5.0, recovered_period_days=5.0),
        _miss_row(
            tic_id="T-wrong", status="not_recovered", top_score=15.0, recovered_period_days=0.5
        ),
        _miss_row(tic_id="T-nocand", status="not_recovered", top_score=None),
        _miss_row(tic_id="T-crash", status="not_recovered", top_score=None, crashed=True),
        {"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": 10.0},
    ]
    misses = concrete_misses(rows, q=0.5, limit=4)
    kinds = [m.kind for m in misses]
    assert kinds == ["below_own_threshold", "wrong_period", "no_candidate", "crashed"]


def test_concrete_misses_orders_ascending_nominal_depth_within_kind():
    rows = [
        _miss_row(
            tic_id="T-deep",
            seed=1,
            injected_rp_rs=0.1,
            status="exact",
            top_score=1.0,
            recovered_period_days=5.0,
        ),
        _miss_row(
            tic_id="T-shallow",
            seed=1,
            injected_rp_rs=0.02,
            status="exact",
            top_score=1.0,
            recovered_period_days=5.0,
        ),
        {"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": 10.0},
    ]
    misses = concrete_misses(rows, q=0.5, limit=8)
    assert [m.tic_id for m in misses] == ["T-shallow", "T-deep"]
    assert misses[0].nominal_depth_ppm < misses[1].nominal_depth_ppm


def test_concrete_misses_respects_limit():
    rows = [
        _miss_row(tic_id=f"T{i}", seed=i, status="not_recovered", top_score=None) for i in range(5)
    ] + [{"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": 10.0}]
    misses = concrete_misses(rows, q=0.5, limit=2)
    assert len(misses) == 2


def test_concrete_misses_deterministic_under_shuffled_input():
    import random

    rows = [
        _miss_row(tic_id="T-below", status="exact", top_score=5.0, recovered_period_days=5.0),
        _miss_row(
            tic_id="T-wrong", status="not_recovered", top_score=15.0, recovered_period_days=0.5
        ),
        _miss_row(tic_id="T-nocand", status="not_recovered", top_score=None),
        _miss_row(tic_id="T-crash", status="not_recovered", top_score=None, crashed=True),
        {"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": 10.0},
    ]
    baseline = concrete_misses(rows, q=0.5, limit=8)
    shuffled = list(rows)
    random.Random(42).shuffle(shuffled)
    assert concrete_misses(shuffled, q=0.5, limit=8) == baseline


def test_concrete_misses_excludes_control_rows():
    rows = [
        {"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": None},
        {"tic_id": "C2", "seed": 2, "case": "control", "status": None, "top_score": 50.0},
    ]
    assert concrete_misses(rows, q=0.5, limit=8) == []


def test_concrete_misses_empty_when_tau_undefined_no_control_rows():
    rows = [_miss_row(status="not_recovered", top_score=None)]
    assert concrete_misses(rows, q=0.5, limit=8) == []


def test_concrete_misses_limit_zero_disables():
    rows = [
        _miss_row(status="not_recovered", top_score=None),
        {"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": 1.0},
    ]
    assert concrete_misses(rows, q=0.5, limit=0) == []


def test_concrete_misses_empty_rows_or_none():
    assert concrete_misses([], q=0.5, limit=8) == []
    assert concrete_misses(None, q=0.5, limit=8) == []


def test_concrete_miss_period_ratio_visible_for_wrong_period():
    rows = [
        _miss_row(
            status="not_recovered", top_score=15.0, true_period_days=5.0, recovered_period_days=7.5
        ),
        {"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": 1.0},
    ]
    misses = concrete_misses(rows, q=0.5, limit=8)
    assert len(misses) == 1
    assert isinstance(misses[0], ConcreteMiss)
    assert misses[0].period_ratio == pytest.approx(1.5)

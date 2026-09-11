"""Tests for the threshold-matched fitness F(q) and behavioral signatures.

The synthetic detector ladder is the metric's falsifier (per the plan): four row sets with a
known quality ordering must come out ordered under F(q), and the score-blind detector -- same
recoveries as the BLS-like one but with uninformative scores -- must be separated from it ONLY
by the thresholded metric, never by unthresholded recall. That last property is the entire
reason F(q) exists.
"""

from __future__ import annotations

import math
import random

import pandas as pd
import pytest

from meridia.evaluation.baseline_benchmark import recall_by_case
from meridia.evolution.fitness import (
    CONTROL_CASE,
    DISPLAY_CASES,
    REAL_FAR_CASE_LABEL,
    ConcreteMiss,
    behavioral_signature,
    classify_miss,
    concrete_misses,
    control_score_summary,
    far_penalty,
    fitness,
    hamming_distance,
    item_universe_from_rows,
    matched_fpr_threshold,
    partial_auc,
    real_far_rate,
    recall_fitness,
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


def test_threshold_is_smallest_control_score_meeting_the_bound_and_null_is_neg_inf():
    rows = [
        {"tic_id": "T1", "seed": 1, "case": "control", "status": None, "top_score": None},
        {"tic_id": "T2", "seed": 1, "case": "control", "status": None, "top_score": 3.0},
        {"tic_id": "T3", "seed": 1, "case": "control", "status": None, "top_score": 7.0},
    ]
    # Controls are [-inf, 3, 7]. mean(s > 3) = 1/3 > 0.1, so 3 is not admissible; 7 is the
    # smallest observed value with mean(s > v) = 0 <= 0.1.
    assert matched_fpr_threshold(rows, 0.1) == 7.0
    # No control rows at all -> undefined, never silently unthresholded.
    assert (
        matched_fpr_threshold(
            [{"tic_id": "T1", "seed": 1, "case": "weak", "status": "exact", "top_score": 9.0}], 0.1
        )
        is None
    )


# --- Phase 5.5-A2: the matched-FPR bound must hold by construction, ties included ---------------
#
# The bug these cover: `tau` used to be `np.quantile(controls, 1 - q, method="higher")` compared
# with a non-strict `score >= tau`. When the control distribution has a point-mass at the selected
# quantile -- exactly what a detector that falls back to a hardcoded constant score on real,
# signal-free data produces (docs/ROADMAP.md Phase 5.5, candidate 245) -- `>=` admits the whole
# tied mass, so the realized false-alarm rate is ~1.0 while the metric claims it is bounded by q.


def _realized_far(control_score_values: list[float], tau: float) -> float:
    """The quantity `matched_fpr_threshold` is supposed to bound: the fraction of this candidate's
    OWN control scores that a detection rule of `score > tau` would flag."""
    return sum(1 for s in control_score_values if s > tau) / len(control_score_values)


def _tied_control_rows(value: float, n: int) -> list[dict]:
    return [
        {"tic_id": f"T{i}", "seed": 1, "case": "control", "status": None, "top_score": value}
        for i in range(n)
    ]


def test_fully_tied_controls_realize_zero_false_alarm_rate():
    """The actual bug, reproduced: every control scores the same constant (a detector's fallback
    value). tau must land ON that value and NOTHING at it may count as a detection."""
    q = 0.1
    controls = _tied_control_rows(0.01, 40)
    tau = matched_fpr_threshold(controls, q)
    assert tau == 0.01
    assert _realized_far([0.01] * 40, tau) == 0.0

    # ...and an injected row scoring that same fallback value is NOT a recovery, however good its
    # status looks. Under the old `>=` rule this scored recall 1.0 on pure noise.
    rows = controls + [
        {"tic_id": f"S{i}", "seed": 1, "case": case, "status": "exact", "top_score": 0.01}
        for i in range(4)
        for case in ("weak", "moderate")
    ]
    assert fitness(rows, q) == 0.0
    by_case = thresholded_recall_by_case(rows, q)
    assert by_case["weak"]["recall"] == 0.0
    assert by_case["moderate"]["recall"] == 0.0


def test_partially_tied_controls_still_respect_the_bound():
    """90% of controls tied at a low fallback value, 10% spread higher -- the realistic shape of
    the degeneracy (a detector that mostly falls back but occasionally produces a real score)."""
    q = 0.1
    values = [0.01] * 89 + [float(i) for i in range(1, 12)]
    rows = [
        {"tic_id": f"T{i}", "seed": 1, "case": "control", "status": None, "top_score": v}
        for i, v in enumerate(values)
    ]
    tau = matched_fpr_threshold(rows, q)
    far = _realized_far(values, tau)
    assert far <= q
    # 11 of 100 controls sit above the tied mass -- one more than the q budget allows -- so the
    # threshold stops at the lowest of them rather than dropping onto the tied value.
    assert tau == 1.0
    assert far == pytest.approx(0.10)


def test_well_separated_controls_preserve_discrimination():
    """The non-degenerate case must be unaffected: a spread-out control distribution still yields
    a threshold that sits between noise and signal, and still separates the ladder's detectors."""
    q = 0.1
    control_values = [float(i) for i in range(20)]  # 0..19, no ties
    rows = [
        {"tic_id": f"T{i}", "seed": 1, "case": "control", "status": None, "top_score": v}
        for i, v in enumerate(control_values)
    ] + [
        {"tic_id": "S1", "seed": 1, "case": "weak", "status": "exact", "top_score": 50.0},
        {"tic_id": "S2", "seed": 1, "case": "weak", "status": "exact", "top_score": 5.0},
        {"tic_id": "S3", "seed": 1, "case": "moderate", "status": "exact", "top_score": 50.0},
        {"tic_id": "S4", "seed": 1, "case": "moderate", "status": "exact", "top_score": 5.0},
    ]
    tau = matched_fpr_threshold(rows, q)
    assert tau == 17.0  # floor(0.1 * 20) = 2 controls (18, 19) may exceed it
    assert _realized_far(control_values, tau) == pytest.approx(0.1)
    # High-scoring injections clear it, noise-level ones do not -- discrimination intact.
    assert fitness(rows, q) == 0.5

    # And the metric's own falsifier still holds end to end (same assertion as the ladder test).
    assert fitness(_oracle(), q) > fitness(_bls_like(), q) > fitness(_score_blind(), q)


@pytest.mark.parametrize("q", [0.01, 0.05, 0.1, 0.25, 0.5])
def test_realized_far_never_exceeds_q_over_random_distributions(q):
    """Property: for ANY control-score distribution -- heavy ties, light ties, continuous, all
    identical, single-element, no-candidate -infs mixed in -- the realized false-alarm rate over
    the control set tau was derived from is <= q. This is the guarantee the old quantile-based
    threshold silently failed to provide."""
    rng = random.Random(20260909)
    for _ in range(300):
        n = rng.randint(1, 120)
        shape = rng.choice(("continuous", "heavy_tie", "all_tied", "few_values", "with_neg_inf"))
        if shape == "continuous":
            values = [rng.gauss(0.0, 1.0) for _ in range(n)]
        elif shape == "heavy_tie":
            tied = rng.choice((0.01, 0.0, -3.0))
            values = [tied if rng.random() < 0.85 else rng.gauss(5.0, 2.0) for _ in range(n)]
        elif shape == "all_tied":
            values = [rng.choice((0.01, 7.0, -1.0))] * n
        elif shape == "few_values":
            values = [rng.choice((1.0, 2.0, 3.0)) for _ in range(n)]
        else:
            values = [-math.inf if rng.random() < 0.3 else rng.gauss(0.0, 1.0) for _ in range(n)]
        rows = [
            {"tic_id": f"T{i}", "seed": 1, "case": "control", "status": None, "top_score": v}
            for i, v in enumerate(values)
        ]
        tau = matched_fpr_threshold(rows, q)
        assert tau is not None
        assert _realized_far(values, tau) <= q, (shape, n, q, tau)
        # tau is always an OBSERVED control score, never an interpolated one.
        assert any(v == tau for v in values)


def test_threshold_edge_cases():
    q = 0.1
    # Single control row -> tau is that score, realized FAR 0.
    assert matched_fpr_threshold(_tied_control_rows(4.0, 1), q) == 4.0
    # Every control a no-candidate (-inf): tau is -inf, which no control exceeds, but any finite
    # injected score does.
    all_null = [
        {"tic_id": f"T{i}", "seed": 1, "case": "control", "status": None, "top_score": None}
        for i in range(5)
    ]
    tau = matched_fpr_threshold(all_null, q)
    assert tau == -math.inf
    assert _realized_far([-math.inf] * 5, tau) == 0.0
    # A NaN control score is treated as +inf (conservative), never silently mis-sorted: with
    # n = 5 the budget is floor(0.1 * 5) = 0 exceedances, so tau is pushed all the way to +inf.
    nan_rows = _tied_control_rows(1.0, 4) + [
        {"tic_id": "Tn", "seed": 1, "case": "control", "status": None, "top_score": float("nan")}
    ]
    assert matched_fpr_threshold(nan_rows, q) == math.inf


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


# --- Phase 5.5-F landmine fixes: negation -> explicit positive-case allowlist -------------------
#
# `partial_auc` used to select ROC positives as `case != CONTROL_CASE`, and `concrete_misses`
# used to skip only `CONTROL_CASE`. Both now use the `DISPLAY_CASES` allowlist their own
# docstrings already claimed. These tests exist to prove two separate things:
#   1. the change is a genuine NO-OP on every row set that exists today (no `real_far` rows have
#      ever been written), so it can land as its own commit ahead of any behavior change; and
#   2. the change actually BITES once a non-injected, non-control case shows up -- otherwise the
#      "fix" would be decorative.


def _legacy_partial_auc_positive_rows(rows):
    """The pre-fix positive selection, verbatim: everything that is not the control case."""
    return [row for row in rows if row.get("case") != CONTROL_CASE]


def _new_partial_auc_positive_rows(rows):
    return [row for row in rows if row.get("case") in DISPLAY_CASES]


def _today_row_sets():
    """Row sets spanning every case combination the live pipeline can currently produce --
    stage3's full weak/moderate/easy/control battery and the partial sets earlier stages emit."""
    control = [{"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": 1.0}]
    control2 = [{"tic_id": "C2", "seed": 2, "case": "control", "status": None, "top_score": None}]
    weak = [
        {
            "tic_id": "T1",
            "seed": 1,
            "case": "weak",
            "status": "exact",
            "top_score": 8.0,
            "injected_rp_rs": 0.025,
            "true_period_days": 5.0,
        }
    ]
    moderate = [
        {
            "tic_id": "T1",
            "seed": 1,
            "case": "moderate",
            "status": "not_recovered",
            "top_score": 2.0,
            "injected_rp_rs": 0.06,
            "true_period_days": 5.0,
        }
    ]
    easy = [
        {
            "tic_id": "T2",
            "seed": 1,
            "case": "easy",
            "status": "harmonic",
            "top_score": 20.0,
            "injected_rp_rs": 0.12,
            "true_period_days": 5.0,
        }
    ]
    return [
        control + control2 + weak + moderate + easy,
        control + weak + moderate,
        control + easy,
        control * 3 + weak * 2 + easy,
        control + weak,
    ]


@pytest.mark.parametrize("q", [0.1, 0.25, 0.5])
def test_partial_auc_positive_allowlist_is_a_no_op_on_current_cases(q):
    for rows in _today_row_sets():
        # The selection itself is identical, element for element and in the same order...
        assert _legacy_partial_auc_positive_rows(rows) == _new_partial_auc_positive_rows(rows)
        # ...so the metric it feeds is bit-identical too (not merely approx-equal).
        assert repr(partial_auc(rows, q)) == repr(partial_auc(list(rows), q))


def test_concrete_misses_allowlist_is_a_no_op_on_current_cases():
    for rows in _today_row_sets():
        legacy = [row for row in rows if row.get("case") != CONTROL_CASE]
        new = [row for row in rows if row.get("case") in DISPLAY_CASES]
        assert legacy == new
        # And the rendered misses are unchanged.
        assert concrete_misses(rows, q=0.5, limit=8) == concrete_misses(list(rows), q=0.5, limit=8)


def test_partial_auc_allowlist_excludes_real_far_rows():
    """The fix has teeth: a real_far row scoring highly on inverted real noise is a FALSE ALARM.
    Under the old negation it would have been enrolled as a ROC positive and *raised* pAUC."""
    base = [{"case": "control", "top_score": 1.0}] * 4 + [
        {"case": "weak", "status": "exact", "top_score": 10.0}
    ] * 4
    real_far = [
        {"case": "real_far", "status": None, "top_score": 99.0, "true_period_days": None}
    ] * 4
    assert partial_auc(base, 0.5) == 1.0
    # Allowlist: real_far rows are simply not positives, so pAUC is untouched.
    assert partial_auc(base + real_far, 0.5) == partial_auc(base, 0.5)
    # The old negation would instead have counted them, changing the answer.
    assert len(_legacy_partial_auc_positive_rows(base + real_far)) == 8
    assert len(_new_partial_auc_positive_rows(base + real_far)) == 4


def test_concrete_misses_excludes_real_far_rows():
    """A real_far row has no ground truth to miss -- showing it to the LLM as a concrete failure
    to fix would teach exactly the wrong lesson (not firing there is CORRECT)."""
    rows = [
        {"tic_id": "C1", "seed": 1, "case": "control", "status": None, "top_score": 1.0},
        {
            "tic_id": "R1",
            "seed": 942,
            "case": "real_far",
            "status": None,
            "top_score": None,
            "true_period_days": None,
            "injected_rp_rs": None,
            "crashed": True,
        },
    ]
    assert concrete_misses(rows, q=0.5, limit=8) == []


# --- Phase 5.5-F: F'(q) = f_recall(q) * far_penalty(far_real) ----------------------------------


def test_real_far_case_label_matches_the_benchmark_case():
    """fitness.py deliberately spells the label as a literal to stay import-free, so pin the two
    together -- a rename on one side must fail here, not silently split the pipeline in half."""
    from meridia.evaluation.benchmark import REAL_FAR_CASE

    assert REAL_FAR_CASE_LABEL == REAL_FAR_CASE.label


def _rf_rows(n_alarm, n_quiet, n_crashed=0, tau_clearing=10.0, below=0.5):
    rows = []
    for _ in range(n_alarm):
        rows.append({"case": "real_far", "status": None, "top_score": tau_clearing})
    for _ in range(n_quiet):
        rows.append({"case": "real_far", "status": None, "top_score": below})
    for _ in range(n_crashed):
        rows.append({"case": "real_far", "status": None, "top_score": None, "crashed": True})
    return rows


def _recall_rows(recovered):
    """4 controls at 1.0 (so tau == 1.0), plus weak+moderate rows."""
    rows = [
        {"tic_id": f"C{i}", "seed": 0, "case": "control", "status": None, "top_score": 1.0}
        for i in range(4)
    ]
    for case in ("weak", "moderate"):
        rows.append(
            {
                "tic_id": "T1",
                "seed": 0,
                "case": case,
                "status": "exact" if recovered else "not_recovered",
                "top_score": 10.0 if recovered else 0.5,
                "true_period_days": 5.0,
            }
        )
    return rows


def test_far_penalty_shape_flat_then_linear_then_zero():
    q, cap = 0.10, 0.50
    # Flat 1.0 across the whole [0, q] region -- deliberate: q is the declared operating point,
    # and rewarding improvement below it would pressure tau upward and trade away recall.
    assert far_penalty(0.0, q, cap) == pytest.approx(1.0)
    assert far_penalty(0.05, q, cap) == pytest.approx(1.0)
    assert far_penalty(0.10, q, cap) == pytest.approx(1.0)
    # Linear ramp across [q, cap].
    assert far_penalty(0.20, q, cap) == pytest.approx(0.75)
    assert far_penalty(0.30, q, cap) == pytest.approx(0.50)
    assert far_penalty(0.40, q, cap) == pytest.approx(0.25)
    # Absorbing zero at and beyond the cap.
    assert far_penalty(0.50, q, cap) == pytest.approx(0.0)
    assert far_penalty(0.99, q, cap) == pytest.approx(0.0)
    assert far_penalty(1.0, q, cap) == pytest.approx(0.0)


def test_crashed_real_far_rows_count_as_alarms():
    """A detector that crashes on inverted real flux has FAILED on real data -- that is exactly
    what this axis measures. Dropping the rows would hand the worst offenders no penalty."""
    rows = _recall_rows(True) + _rf_rows(n_alarm=0, n_quiet=0, n_crashed=4)
    assert real_far_rate(rows, 0.1) == pytest.approx(1.0)
    # Crashes count in the DENOMINATOR too, not just the numerator.
    mixed = _recall_rows(True) + _rf_rows(n_alarm=0, n_quiet=2, n_crashed=2)
    assert real_far_rate(mixed, 0.1) == pytest.approx(0.5)


def test_all_crashed_real_far_is_penalized_not_dropped():
    """The common case this item exists to fix: rows exist but all crashed -> far_real 1.0 ->
    F' = 0. Penalized, and specifically NOT undefined."""
    rows = _recall_rows(True) + _rf_rows(0, 0, n_crashed=4)
    assert recall_fitness(rows, 0.1) == pytest.approx(1.0)
    assert fitness(rows, 0.1) == pytest.approx(0.0)
    assert fitness(rows, 0.1) is not None


def test_no_real_far_rows_is_undefined_only_when_the_axis_was_expected():
    """Two DISJOINT undefined-value cases that must not collapse into one: the sub-stage never
    completed (undefined) vs. the axis being switched off for the run (pre-5.5-F behavior)."""
    rows = _recall_rows(True)
    assert real_far_rate(rows, 0.1) is None
    # Axis off / legacy caller: F' == f_recall, exactly as before this feature existed.
    assert fitness(rows, 0.1) == pytest.approx(1.0)
    # Axis expected but missing: undefined, NOT silently unpenalized.
    assert fitness(rows, 0.1, require_real_far=True) is None


def _degenerate_rows():
    """The candidate-245 constant-score pathology: every score -- controls and injections alike
    -- collapses to the same 0.01 fallback, and the derived tau lands on that same tied value."""
    rows = [{"case": "control", "status": None, "top_score": 0.01}] * 4
    for case in ("weak", "moderate"):
        rows.append({"case": case, "status": "exact", "top_score": 0.01, "true_period_days": 5.0})
    # It scores real noise at a value BELOW its own tau, so its measured far_real is a "perfect"
    # 0.0 -- the point being that a low FAR is not on its own evidence of anything.
    return rows + _rf_rows(n_alarm=0, n_quiet=4, below=0.0)


def test_degenerate_candidate_gets_a_perfect_far_real_which_must_not_be_rewarded():
    """far_real == 0.0 for the WORST detector in the archive, so far_penalty == 1.0 for it.

    This is the whole reason the real-noise term is MULTIPLICATIVE rather than an additive bonus:
    an additive "low FAR" reward would hand this candidate free score, re-rewarding the exact
    pathology Phase 5.5 exists to eliminate. Under a product it can only ever be neutral."""
    rows = _degenerate_rows()
    assert real_far_rate(rows, 0.1) == pytest.approx(0.0)
    assert far_penalty(0.0, 0.1) == pytest.approx(1.0)
    # F' is exactly f_recall here -- the penalty neither helps nor hurts.
    assert fitness(rows, 0.1) == pytest.approx(recall_fitness(rows, 0.1))


def test_degenerate_candidate_collapses_to_zero_under_the_strict_bound():
    """Phase 5.5-A2 (PR #99) merged: `_clears_tau`'s comparator is now the strict `>`, so a
    candidate whose injections sit exactly ON tau (the tied point-mass that promoted candidate
    245 under the old non-strict `>=`) no longer counts as a recovery -- f_recall collapses to 0,
    making F' = 0 absorbing regardless of far_penalty.

    5.5-F routes both `_row_recovered` and `real_far_rate` through the same `_clears_tau` helper,
    so this zeroing is automatic rather than something 5.5-F has to reimplement."""
    rows = _degenerate_rows()
    assert recall_fitness(rows, 0.1) == pytest.approx(0.0)
    assert fitness(rows, 0.1) == pytest.approx(0.0)
    # And the product keeps it at zero even though its far_penalty is a full 1.0.
    assert far_penalty(real_far_rate(rows, 0.1), 0.1) == pytest.approx(1.0)


def test_fitness_scales_recall_by_the_penalty():
    rows = _recall_rows(True) + _rf_rows(n_alarm=1, n_quiet=3)  # far_real = 0.25
    assert real_far_rate(rows, 0.1) == pytest.approx(0.25)
    assert fitness(rows, 0.1) == pytest.approx(1.0 * far_penalty(0.25, 0.1))
    assert fitness(rows, 0.1) == pytest.approx(0.625)


def test_real_far_rows_do_not_contribute_to_tau_or_recall():
    """real_far rows must be invisible to the threshold (control-only) and to the recall table
    (DISPLAY_CASES only) -- they may ONLY act through far_penalty."""
    base = _recall_rows(True)
    with_rf = base + _rf_rows(n_alarm=4, n_quiet=0, tau_clearing=1e6)
    assert matched_fpr_threshold(with_rf, 0.1) == matched_fpr_threshold(base, 0.1)
    assert recall_fitness(with_rf, 0.1) == recall_fitness(base, 0.1)
    assert "real_far" not in (thresholded_recall_by_case(with_rf, 0.1) or {})


def test_score_rows_carries_the_three_factors():
    rows = _recall_rows(True) + _rf_rows(n_alarm=1, n_quiet=3)
    scored = score_rows(rows, 0.1, universe=[])
    assert scored.f_recall == pytest.approx(1.0)
    assert scored.far_real == pytest.approx(0.25)
    assert scored.far_penalty == pytest.approx(0.625)
    assert scored.fitness == pytest.approx(scored.f_recall * scored.far_penalty)
    # And they are None (not 0.0) when the axis produced nothing -- a "found nothing" zero and an
    # "unmeasured" None must stay distinguishable in the archive.
    plain = score_rows(_recall_rows(True), 0.1, universe=[])
    assert plain.far_real is None and plain.far_penalty is None


def test_fitness_module_has_no_coverage_or_duty_cycle_import():
    """Roadmap 6.0.8 (duty-cycle/fractional transit-coverage model) boundary test, mirroring
    `test_llm_prompts.py`'s AST import-check pattern: `fitness.py` (and, transitively, everything
    it feeds -- `promotion_gate.py`, `evolution/loop.py`, `funnel.py`) must never import the
    reporting-only coverage/duty-cycle machinery this phase built
    (`data/quality_gaps.py`, `evolution/gap_recall_impact.py`,
    `evaluation/completeness_regimes.py`). Per roadmap 6.0.8's explicit non-goal: no coverage/
    `N_eff` field may reach `archive`/`candidate_metrics`, and the read-only direction
    (`gap_recall_impact.py` reads from `fitness.py`, never the reverse) must be preserved.

    Two checks: (1) a structural AST import check, same as `test_llm_prompts.py`'s tripwires; (2)
    a source-text identifier scan for `coverage`/`duty_cycle`/`n_effective`, since a bare numeric
    leak (a coverage-derived float threaded in without an import) would not be caught by (1) alone
    -- this is the KNOWN RESIDUAL GAP those tripwires' own docstrings already document, applied
    here too."""
    import ast
    import inspect

    from meridia.evolution import fitness as fitness_module

    source = inspect.getsource(fitness_module)
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    forbidden_modules = ("quality_gaps", "gap_recall_impact", "completeness_regimes")
    for forbidden in forbidden_modules:
        assert not any(forbidden in name for name in imported_modules), (
            f"fitness.py must never import a module matching {forbidden!r} -- found: "
            f"{[n for n in imported_modules if forbidden in n]}"
        )

    lowered_source = source.lower()
    for identifier in ("coverage", "duty_cycle", "n_effective"):
        assert identifier not in lowered_source, (
            f"fitness.py must never contain the identifier {identifier!r} -- roadmap 6.0.8's "
            "coverage/duty-cycle reporting machinery must stay out of the fitness/promotion-gate "
            "boundary entirely"
        )

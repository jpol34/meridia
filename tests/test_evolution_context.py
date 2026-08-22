from __future__ import annotations

import pytest

from transitforge.evolution.context import (
    false_positive_rate,
    format_recall_delta,
    monotonicity_warning,
    paired_significance_test,
    recall_delta_vs_baseline,
)

_BASELINE = [
    {"case": "easy", "n": 14, "recall": 1.0, "exact_recall": 1.0},
    {"case": "moderate", "n": 14, "recall": 0.857, "exact_recall": 0.857},
    {"case": "weak", "n": 14, "recall": 0.143, "exact_recall": 0.071},
]


def test_recall_delta_vs_baseline_computes_per_case_difference():
    candidate = [
        {"case": "easy", "n": 14, "recall": 0.214, "exact_recall": 0.214},
        {"case": "moderate", "n": 14, "recall": 0.643, "exact_recall": 0.643},
        {"case": "weak", "n": 14, "recall": 0.143, "exact_recall": 0.071},
    ]
    deltas = recall_delta_vs_baseline(candidate, _BASELINE)

    assert deltas["easy"] == _approx(0.214 - 1.0)
    assert deltas["moderate"] == _approx(0.643 - 0.857)
    assert deltas["weak"] == _approx(0.0)


def test_recall_delta_ignores_cases_missing_from_baseline():
    candidate = [{"case": "control", "n": 5, "recall": 0.0, "exact_recall": 0.0}]
    assert recall_delta_vs_baseline(candidate, _BASELINE) == {}


def test_format_recall_delta_orders_by_difficulty_and_signs_positives():
    text = format_recall_delta({"weak": 0.05, "easy": -0.786, "moderate": -0.214})
    assert text == "easy -78.6pp, moderate -21.4pp, weak +5.0pp"


def test_format_recall_delta_empty_returns_na():
    assert format_recall_delta({}) == "n/a"


def test_monotonicity_warning_flags_easy_below_moderate():
    """Regression test: this is exactly the pattern that surfaced a real candidate-selection
    bug in a live run (easy recall 21.4% < moderate recall 64.3%) -- a general, method-agnostic
    sanity check, not tuned to that candidate's specific implementation."""
    recall_by_case = [
        {"case": "easy", "n": 14, "recall": 0.214, "exact_recall": 0.214},
        {"case": "moderate", "n": 14, "recall": 0.643, "exact_recall": 0.643},
        {"case": "weak", "n": 14, "recall": 0.143, "exact_recall": 0.071},
    ]
    warning = monotonicity_warning(recall_by_case)
    assert warning is not None
    assert "non-monotonic" in warning


def test_monotonicity_warning_none_for_well_ordered_recall():
    recall_by_case = [
        {"case": "easy", "n": 14, "recall": 1.0, "exact_recall": 1.0},
        {"case": "moderate", "n": 14, "recall": 0.7, "exact_recall": 0.7},
        {"case": "weak", "n": 14, "recall": 0.2, "exact_recall": 0.2},
    ]
    assert monotonicity_warning(recall_by_case) is None


def test_monotonicity_warning_handles_missing_cases():
    assert (
        monotonicity_warning([{"case": "weak", "n": 5, "recall": 0.5, "exact_recall": 0.5}]) is None
    )


def _rows(statuses: dict) -> list[dict]:
    """statuses: {(tic_id, seed, case): status}."""
    return [
        {"tic_id": tic, "seed": sd, "case": case, "status": status}
        for (tic, sd, case), status in statuses.items()
    ]


def test_paired_significance_test_significant_on_large_consistent_flip():
    champion = _rows(
        {(f"v{i}", 1, case): "not_recovered" for i in range(8) for case in ("weak", "moderate")}
    )
    candidate = _rows(
        {(f"v{i}", 1, case): "exact" for i in range(8) for case in ("weak", "moderate")}
    )

    result = paired_significance_test(champion, candidate)

    assert result.n_discordant == 16
    assert result.significant is True
    assert result.p_value < 0.05


def test_paired_significance_test_not_significant_on_small_or_mixed_flip():
    """A single discordant pair out of many is not enough evidence to call it significant --
    guards against promoting on a large-looking-but-noisy margin."""
    champion = _rows(
        {(f"v{i}", 1, case): "not_recovered" for i in range(8) for case in ("weak", "moderate")}
    )
    candidate = _rows(
        {(f"v{i}", 1, case): "not_recovered" for i in range(8) for case in ("weak", "moderate")}
    )
    candidate[0]["status"] = "exact"  # exactly one discordant pair

    result = paired_significance_test(champion, candidate)

    assert result.n_discordant == 1
    assert result.significant is False


def test_paired_significance_test_zero_discordant_pairs_is_not_an_error():
    champion = _rows({("v0", 1, "weak"): "exact"})
    candidate = _rows({("v0", 1, "weak"): "exact"})

    result = paired_significance_test(champion, candidate)

    assert result.n_discordant == 0
    assert result.significant is False
    assert result.p_value == 1.0


def test_paired_significance_test_only_pairs_shared_keys_on_weak_and_moderate_cases():
    """Rows present on only one side (unmatched tic_id/seed/case) and easy/control cases must not
    contribute to the discordant count -- pairing is restricted to what actually drives
    recall_score."""
    champion = _rows(
        {
            ("v0", 1, "weak"): "not_recovered",
            ("v0", 1, "easy"): "not_recovered",  # excluded: not weak/moderate
            ("v1", 1, "weak"): "not_recovered",  # unmatched: candidate has no v1/1/weak row
        }
    )
    candidate = _rows(
        {
            ("v0", 1, "weak"): "exact",
            ("v0", 1, "easy"): "exact",  # excluded: not weak/moderate
            ("v2", 1, "weak"): "exact",  # unmatched: champion has no v2/1/weak row
        }
    )

    result = paired_significance_test(champion, candidate)

    assert result.n_discordant == 1


def _approx(value: float) -> float:
    import pytest

    return pytest.approx(value, abs=1e-6)


def test_false_positive_rate_none_when_no_control_rows():
    rows = [
        {
            "tic_id": "v0",
            "seed": 1,
            "case": "weak",
            "true_period_days": 3.0,
            "status": "exact",
            "top_score": 5.0,
        }
    ]
    assert false_positive_rate(rows) is None


def test_false_positive_rate_none_when_no_injected_case_ever_recovered():
    rows = [
        {
            "tic_id": "w0",
            "seed": 1,
            "case": "weak",
            "true_period_days": 3.0,
            "status": "not_recovered",
            "top_score": 1.0,
        },
        {"tic_id": "v0", "seed": 1, "case": "control", "true_period_days": None, "top_score": None},
        {"tic_id": "v1", "seed": 1, "case": "control", "true_period_days": None, "top_score": 3.2},
    ]
    assert false_positive_rate(rows) is None


def test_false_positive_rate_relative_to_own_recovery_floor():
    # floor = min(2.0, 4.0) = 2.0 among genuinely recovered injected rows.
    # control top_scores: None (excluded), 1.5 (<floor), 2.0 (==floor, counted), 5.0 (>floor, counted)
    # -> 2 of 4 control rows >= floor -> 0.5
    rows = [
        {
            "tic_id": "w0",
            "seed": 1,
            "case": "weak",
            "true_period_days": 3.0,
            "status": "exact",
            "top_score": 2.0,
        },
        {
            "tic_id": "m0",
            "seed": 1,
            "case": "moderate",
            "true_period_days": 5.0,
            "status": "harmonic",
            "top_score": 4.0,
        },
        {"tic_id": "v0", "seed": 1, "case": "control", "true_period_days": None, "top_score": None},
        {"tic_id": "v1", "seed": 1, "case": "control", "true_period_days": None, "top_score": 1.5},
        {"tic_id": "v2", "seed": 1, "case": "control", "true_period_days": None, "top_score": 2.0},
        {"tic_id": "v3", "seed": 1, "case": "control", "true_period_days": None, "top_score": 5.0},
    ]
    assert false_positive_rate(rows) == pytest.approx(0.5)


def test_false_positive_rate_zero_when_no_control_reaches_floor():
    rows = [
        {
            "tic_id": "w0",
            "seed": 1,
            "case": "weak",
            "true_period_days": 3.0,
            "status": "exact",
            "top_score": 2.0,
        },
        {"tic_id": "v0", "seed": 1, "case": "control", "true_period_days": None, "top_score": None},
        {"tic_id": "v1", "seed": 1, "case": "control", "true_period_days": None, "top_score": None},
    ]
    assert false_positive_rate(rows) == pytest.approx(0.0)

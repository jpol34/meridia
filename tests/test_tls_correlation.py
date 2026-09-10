from __future__ import annotations

import pytest

from meridia.evolution.tls_correlation import TlsCorrelationStats, compute_tls_correlation


def _row(tic_id: str, seed: int, case: str, top_score: float | None) -> dict:
    return {"tic_id": tic_id, "seed": seed, "case": case, "top_score": top_score}


def test_compute_tls_correlation_perfect_agreement():
    bls_rows = [
        _row("t0", 1, "weak", 1.0),
        _row("t1", 1, "weak", 2.0),
        _row("t2", 1, "moderate", 3.0),
        _row("t3", 1, "moderate", 4.0),
    ]
    tls_rows = [
        _row("t0", 1, "weak", 10.0),
        _row("t1", 1, "weak", 20.0),
        _row("t2", 1, "moderate", 30.0),
        _row("t3", 1, "moderate", 40.0),
    ]
    stats = compute_tls_correlation(bls_rows, tls_rows, tau_bls=None, tau_tls=None)
    assert isinstance(stats, TlsCorrelationStats)
    assert stats.n_items == 4
    assert stats.n_items_weak == 2
    assert stats.n_items_moderate == 2
    assert stats.n_items_easy == 0
    assert stats.n_items_control == 0
    assert stats.n_items_real_far == 0
    assert stats.n_items_dropped_asymmetric == 0
    assert stats.kendall_tau == pytest.approx(1.0)
    assert stats.kendall_pvalue is not None
    assert stats.spearman_rho == pytest.approx(1.0)
    assert stats.spearman_pvalue is not None


def test_compute_tls_correlation_perfect_disagreement():
    bls_rows = [_row(f"t{i}", 1, "weak", float(i)) for i in range(4)]
    tls_rows = [_row(f"t{i}", 1, "weak", float(3 - i)) for i in range(4)]
    stats = compute_tls_correlation(bls_rows, tls_rows, tau_bls=None, tau_tls=None)
    assert stats.kendall_tau == pytest.approx(-1.0)
    assert stats.spearman_rho == pytest.approx(-1.0)


def test_compute_tls_correlation_drops_asymmetric_rows_and_logs():
    """A row present in only one of the two row sets (a per-star benchmark failure on one side)
    must be dropped from the join and logged, not silently absorbed into n_items."""
    bls_rows = [
        _row("t0", 1, "weak", 1.0),
        _row("t1", 1, "weak", 2.0),
        _row("only-bls", 1, "weak", 5.0),
    ]
    tls_rows = [
        _row("t0", 1, "weak", 10.0),
        _row("t1", 1, "weak", 20.0),
        _row("only-tls", 1, "weak", 50.0),
    ]
    logged: list[str] = []
    stats = compute_tls_correlation(
        bls_rows, tls_rows, tau_bls=None, tau_tls=None, log=logged.append
    )
    assert stats.n_items == 2
    assert stats.n_items_dropped_asymmetric == 2
    assert logged
    assert "dropped" in logged[0]


def test_compute_tls_correlation_counts_control_and_real_far_beyond_difficulty_tiers():
    """Adversarial-review correction: stage3_rows_for_trusted_detector unconditionally appends
    control rows (and real_far rows when enabled) on top of the weak/moderate/easy DEFAULT_CASES
    rows -- n_items must cover the full joined universe, exceeding the three named tiers' sum."""
    bls_rows = [
        _row("t0", 1, "weak", 1.0),
        _row("t0", 1, "control", 0.1),
        _row("t0", 1, "real_far", 0.2),
    ]
    tls_rows = [
        _row("t0", 1, "weak", 10.0),
        _row("t0", 1, "control", 1.0),
        _row("t0", 1, "real_far", 2.0),
    ]
    stats = compute_tls_correlation(bls_rows, tls_rows, tau_bls=None, tau_tls=None)
    assert stats.n_items == 3
    assert stats.n_items_weak == 1
    assert stats.n_items_moderate == 0
    assert stats.n_items_easy == 0
    assert stats.n_items_control == 1
    assert stats.n_items_real_far == 1
    assert stats.n_items > stats.n_items_weak + stats.n_items_moderate + stats.n_items_easy


def test_compute_tls_correlation_recovery_concordance_uses_each_detectors_own_threshold():
    bls_rows = [
        _row("t0", 1, "weak", 5.0),  # passes tau_bls=3.0
        _row("t1", 1, "weak", 1.0),  # fails tau_bls=3.0
    ]
    tls_rows = [
        _row("t0", 1, "weak", 5.0),  # passes tau_tls=3.0 -- agrees with BLS (pass/pass)
        _row("t1", 1, "weak", 9.0),  # passes tau_tls=3.0 -- disagrees with BLS (fail/pass)
    ]
    stats = compute_tls_correlation(bls_rows, tls_rows, tau_bls=3.0, tau_tls=3.0)
    assert stats.recovery_concordance == pytest.approx(0.5)


def test_compute_tls_correlation_recovery_concordance_uses_strict_tau_comparison():
    """Regression test for a real bug found by /code-review: recovery_concordance must use
    fitness.py's _clears_tau (strict `>`), not `>=`. A score sitting exactly ON tau is not a
    corner case here -- matched_fpr_threshold returns the k-th largest control score, so tau IS
    one of the observed scores by construction, and a `>=` implementation would misclassify that
    exact control row as a "pass" -- the same tied-threshold degeneracy that caused the
    candidate-245 promotion bug (docs/ROADMAP.md Phase 5.5).

    Constructed so `>=` and `>` disagree on the outcome, not just the reasoning: BLS's score sits
    exactly on tau_bls (a tie), TLS's score clearly clears tau_tls (not a tie). Under `>=` the BLS
    tie reads as "pass", agreeing with TLS's clear pass -> concordance 1.0. Under the correct
    strict `>`, the BLS tie reads as "fail" while TLS passes -> discordant -> concordance 0.0."""
    bls_rows = [_row("t0", 1, "weak", 3.0)]  # top_score exactly equals tau_bls -- a tie
    tls_rows = [_row("t0", 1, "weak", 9.0)]  # top_score clearly above tau_tls -- not a tie
    stats = compute_tls_correlation(bls_rows, tls_rows, tau_bls=3.0, tau_tls=3.0)
    assert stats.recovery_concordance == pytest.approx(0.0)


def test_compute_tls_correlation_recovery_concordance_none_without_both_thresholds():
    bls_rows = [_row("t0", 1, "weak", 5.0)]
    tls_rows = [_row("t0", 1, "weak", 5.0)]
    assert (
        compute_tls_correlation(bls_rows, tls_rows, tau_bls=None, tau_tls=3.0).recovery_concordance
        is None
    )
    assert (
        compute_tls_correlation(bls_rows, tls_rows, tau_bls=3.0, tau_tls=None).recovery_concordance
        is None
    )


def test_compute_tls_correlation_weak_case_spearman_rho_restricted_to_weak_case():
    bls_rows = [
        _row("t0", 1, "weak", 1.0),
        _row("t1", 1, "weak", 2.0),
        _row("t2", 1, "easy", 100.0),
        _row("t3", 1, "easy", 1.0),
    ]
    tls_rows = [
        _row("t0", 1, "weak", 10.0),
        _row("t1", 1, "weak", 20.0),
        _row("t2", 1, "easy", 1.0),
        _row("t3", 1, "easy", 100.0),
    ]
    stats = compute_tls_correlation(bls_rows, tls_rows, tau_bls=None, tau_tls=None)
    # Overall correlation is pulled down by the easy-case disagreement; the weak-only rho sees
    # only the two perfectly-agreeing weak rows.
    assert stats.weak_case_spearman_rho == pytest.approx(1.0)
    assert stats.kendall_tau is not None
    assert stats.kendall_tau < 1.0


def test_compute_tls_correlation_none_below_two_scoreable_items():
    bls_rows = [_row("t0", 1, "weak", 1.0)]
    tls_rows = [_row("t0", 1, "weak", 1.0)]
    stats = compute_tls_correlation(bls_rows, tls_rows, tau_bls=None, tau_tls=None)
    assert stats.n_items == 1
    assert stats.kendall_tau is None
    assert stats.kendall_pvalue is None
    assert stats.spearman_rho is None
    assert stats.spearman_pvalue is None
    assert stats.weak_case_spearman_rho is None


def test_compute_tls_correlation_none_score_pairs_counted_in_n_items_but_excluded_from_correlation():
    bls_rows = [
        _row("t0", 1, "weak", 1.0),
        _row("t1", 1, "weak", 2.0),
        _row("t2", 1, "weak", None),
    ]
    tls_rows = [
        _row("t0", 1, "weak", 10.0),
        _row("t1", 1, "weak", 20.0),
        _row("t2", 1, "weak", None),
    ]
    stats = compute_tls_correlation(bls_rows, tls_rows, tau_bls=None, tau_tls=None)
    assert stats.n_items == 3
    assert stats.n_items_weak == 3
    # Only the 2 scoreable pairs feed the correlation; both perfectly agree.
    assert stats.kendall_tau == pytest.approx(1.0)

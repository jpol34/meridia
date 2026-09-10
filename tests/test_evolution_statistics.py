from __future__ import annotations

import pytest

from meridia.evolution.fitness import (
    far_penalty,
    matched_fpr_threshold,
    real_far_rate,
    recall_fitness,
)
from meridia.evolution.statistics import bootstrap_recall_ci, paired_bootstrap_delta


def _rows(star_statuses: dict) -> list[dict]:
    """star_statuses: {tic_id: [status, status, ...]} -- one row per status entry, all tagged
    "weak" case (case label doesn't matter to recall_by_case beyond grouping)."""
    rows = []
    for tic_id, statuses in star_statuses.items():
        for i, status in enumerate(statuses):
            rows.append(
                {
                    "tic_id": tic_id,
                    "seed": i,
                    "case": "weak",
                    "true_period_days": 3.0,
                    "status": status,
                }
            )
    return rows


def test_bootstrap_ci_none_with_fewer_than_two_stars():
    rows = _rows({"v0": ["exact", "exact"]})
    assert bootstrap_recall_ci(rows, n_resamples=100, seed=0) is None


def test_bootstrap_ci_none_on_empty_rows():
    assert bootstrap_recall_ci([], n_resamples=100, seed=0) is None


def test_bootstrap_ci_deterministic_given_fixed_seed():
    rows = _rows(
        {
            "v0": ["exact", "exact", "not_recovered"],
            "v1": ["not_recovered", "not_recovered", "exact"],
            "v2": ["exact", "not_recovered", "not_recovered"],
        }
    )
    ci_a = bootstrap_recall_ci(rows, n_resamples=500, seed=42)
    ci_b = bootstrap_recall_ci(rows, n_resamples=500, seed=42)
    assert ci_a == ci_b


def test_bootstrap_ci_exact_on_fully_uniform_case():
    """When every star has identical recall (all exact), every possible resample -- with
    replacement, any composition -- must score exactly 1.0, so the CI collapses to a point."""
    rows = _rows({f"v{i}": ["exact"] * 4 for i in range(6)})
    ci = bootstrap_recall_ci(rows, n_resamples=200, seed=1)
    assert ci is not None
    lower, upper = ci
    assert lower == 1.0
    assert upper == 1.0


def test_bootstrap_ci_widens_with_fewer_stars():
    """More independent stars -> resample composition averages out -> tighter CI. Each star is
    fully "good" (all exact) or fully "bad" (all not_recovered), so which stars a resample draws
    genuinely changes the aggregate recall -- unlike a per-star 50/50 mix, where every resample
    scores identically regardless of composition and the CI trivially collapses to a point."""
    small = _rows({"v0": ["exact"] * 4, "v1": ["not_recovered"] * 4})
    large = _rows(
        {f"v{i}": (["exact"] * 4 if i % 2 == 0 else ["not_recovered"] * 4) for i in range(20)}
    )

    small_ci = bootstrap_recall_ci(small, n_resamples=2000, seed=7)
    large_ci = bootstrap_recall_ci(large, n_resamples=2000, seed=7)

    assert small_ci is not None and large_ci is not None
    small_width = small_ci[1] - small_ci[0]
    large_width = large_ci[1] - large_ci[0]
    assert large_width < small_width


# --- P4-1: the promotion bootstrap's executor is a performance dial, not a behavior one ---------


def _stage3_rows(seed_offset: int, recovered_per_star: int) -> list[dict]:
    """Rows shaped like a real stage3 result: injected rows with a status, plus control rows
    carrying the scores tau is derived from."""
    rows = []
    for tic in ("v0", "v1", "v2", "v3"):
        for i in range(4):
            rows.append(
                {
                    "tic_id": tic,
                    "seed": seed_offset + i,
                    "case": "weak",
                    "injected_rp_rs": 0.05,
                    "true_period_days": 3.0,
                    "recovered_period_days": 3.0 if i < recovered_per_star else None,
                    "status": "exact" if i < recovered_per_star else "not_recovered",
                    "top_score": 10.0 + i,
                }
            )
            rows.append(
                {
                    "tic_id": tic,
                    "seed": seed_offset + i,
                    "case": "control",
                    "injected_rp_rs": None,
                    "true_period_days": None,
                    "recovered_period_days": None,
                    "status": None,
                    "top_score": 2.0 + i * 0.5,
                }
            )
    return rows


def _run_bootstraps(executor_kind: str, monkeypatch):
    from meridia.evolution import loop as loop_module
    from meridia.evolution.statistics import paired_bootstrap_delta

    monkeypatch.setenv(loop_module._BOOTSTRAP_EXECUTOR_ENV_VAR, executor_kind)
    challengers = [(_stage3_rows(0, n), 1000 + n) for n in (1, 2, 3)]
    champion = _stage3_rows(0, 1)

    with loop_module._bootstrap_executor(3) as executor:
        futures = [
            executor.submit(paired_bootstrap_delta, rows, champion, 0.1, seed=s, n_resamples=200)
            for rows, s in challengers
        ]
        return [f.result() for f in futures]


def test_bootstrap_executor_defaults_to_threads(monkeypatch):
    """The dial must ship in today's configuration. P4-1's swap is gated on profiling the
    bootstrap block, and that measurement has not been taken."""
    from concurrent.futures import ThreadPoolExecutor

    from meridia.evolution import loop as loop_module

    monkeypatch.delenv(loop_module._BOOTSTRAP_EXECUTOR_ENV_VAR, raising=False)
    with loop_module._bootstrap_executor(2) as executor:
        assert isinstance(executor, ThreadPoolExecutor)


def test_process_and_thread_executors_give_identical_bootstrap_results(monkeypatch):
    """The point of the dial: which executor runs `paired_bootstrap_delta` is a scheduling
    detail, not an input. Results are collected in submission order because Holm zips them
    positionally against the challenger list, and the function's RNG is seeded per call -- so the
    two paths must agree exactly, p-values included."""
    thread_results = _run_bootstraps("thread", monkeypatch)
    process_results = _run_bootstraps("process", monkeypatch)

    assert len(thread_results) == 3
    assert all(r is not None for r in thread_results)
    assert thread_results == process_results  # dataclass equality: every field, exactly


# --- Phase 5.5-F: real_far rows are FIXED, never resampled ------------------------------------
#
# `paired_bootstrap_delta` resamples STARS with replacement. real_far rows come from a different
# split (DEV) over a different star list than the injected/control rows (VALIDATION), and are a
# deliberately fixed quantity within a run. Pooling them into the resample would (a) silently
# inflate `n_stars` from 46 to 66 and (b) inject spurious variance into the gate's CI. These
# tests pin both halves of the intended behavior.

_N_VALIDATION_STARS = 46
_N_REAL_FAR_STARS = 20
_Q = 0.1


def _candidate_rows(recovered_fraction: float, n_real_far_alarms: int) -> list[dict]:
    """One candidate's full stage3 row set.

    Controls are all scored 1.0, so `matched_fpr_threshold` returns tau = 1.0 exactly and the
    thresholding is fully determined -- these tests are about the PARTITIONING, so every other
    moving part is pinned flat on purpose.
    """
    rows: list[dict] = []
    n_recovered = round(recovered_fraction * _N_VALIDATION_STARS)
    for i in range(_N_VALIDATION_STARS):
        tic = f"V{i:03d}"
        rows.append({"tic_id": tic, "seed": 0, "case": "control", "status": None, "top_score": 1.0})
        for case in ("weak", "moderate"):
            hit = i < n_recovered
            rows.append(
                {
                    "tic_id": tic,
                    "seed": 0,
                    "case": case,
                    "true_period_days": 5.0,
                    "injected_rp_rs": 0.025,
                    "status": "exact" if hit else "not_recovered",
                    # 10.0 clears tau=1.0; 0.5 does not.
                    "top_score": 10.0 if hit else 0.5,
                }
            )
    # real_far: 20 DEV stars x 2 realizations = 40 rows. `n_real_far_alarms` of them score above
    # tau (an alarm); the rest score below it.
    n_rf_rows = 0
    for i in range(_N_REAL_FAR_STARS):
        for seed in (900_000, 1_800_000):
            rows.append(
                {
                    "tic_id": f"D{i:03d}",  # DEV stars -- disjoint tic_ids from the V-series
                    "seed": seed,
                    "case": "real_far",
                    "true_period_days": None,
                    "injected_rp_rs": None,
                    "status": None,
                    "top_score": 10.0 if n_rf_rows < n_real_far_alarms else 0.5,
                }
            )
            n_rf_rows += 1
    return rows


def test_paired_bootstrap_does_not_resample_real_far_stars():
    """n_stars must stay 46 (the VALIDATION stars), NOT 66. If real_far's 20 DEV stars leaked
    into the resampled pool, this is the number that would silently change -- and every CI and
    p-value built on it would be quietly wrong rather than visibly broken."""
    rows_a = _candidate_rows(0.5, n_real_far_alarms=8)  # far_real = 8/40 = 0.20
    rows_b = _candidate_rows(0.25, n_real_far_alarms=8)

    result = paired_bootstrap_delta(rows_a, rows_b, q=_Q, seed=7, n_resamples=200)
    assert result is not None
    assert result.n_stars == _N_VALIDATION_STARS
    assert result.n_stars != _N_VALIDATION_STARS + _N_REAL_FAR_STARS


def test_far_penalty_is_a_constant_scalar_across_every_resample():
    """With both candidates carrying the SAME fixed far_penalty p, the entire bootstrap delta
    distribution must be exactly `p x` the recall-only distribution, resample for resample.

    That equality is only possible if the penalty never varies across resamples -- i.e. if the
    real_far rows really are held fixed. Any leakage of real_far into the star resample would
    make p wobble per-resample and break this identity. The same RNG seed and n_resamples are
    used on both sides, so the drawn star sets are identical and the comparison is exact.
    """
    # far_real = 8/40 = 0.20 for BOTH candidates ->
    # far_penalty = (0.50 - 0.20) / (0.50 - 0.10) = 0.75
    expected_penalty = 0.75
    rows_a = _candidate_rows(0.5, n_real_far_alarms=8)
    rows_b = _candidate_rows(0.25, n_real_far_alarms=8)
    assert real_far_rate(rows_a, _Q) == pytest.approx(0.20)
    assert far_penalty(0.20, _Q) == pytest.approx(expected_penalty)

    with_rf = paired_bootstrap_delta(rows_a, rows_b, q=_Q, seed=11, n_resamples=300)
    # The recall-only comparison: identical rows with the real_far block stripped out.
    recall_only = paired_bootstrap_delta(
        [r for r in rows_a if r["case"] != "real_far"],
        [r for r in rows_b if r["case"] != "real_far"],
        q=_Q,
        seed=11,
        n_resamples=300,
    )
    assert with_rf is not None and recall_only is not None

    assert with_rf.n_stars == recall_only.n_stars == _N_VALIDATION_STARS
    assert with_rf.delta_observed == pytest.approx(recall_only.delta_observed * expected_penalty)
    # The whole distribution scales, not just the point estimate -- both CI bounds move by
    # exactly the same factor.
    assert with_rf.ci_lower == pytest.approx(recall_only.ci_lower * expected_penalty)
    assert with_rf.ci_upper == pytest.approx(recall_only.ci_upper * expected_penalty)
    # A pure positive rescale cannot change any delta's SIGN, so the tail counts -- and hence the
    # p-value -- must be identical too.
    assert with_rf.p_value == pytest.approx(recall_only.p_value)


def test_unequal_far_penalties_scale_each_candidate_separately():
    """The general case: delta = f_recall_a * p_a - f_recall_b * p_b, with p_a != p_b both fixed.
    Here candidate B is the better recall detector but fires on real noise far more often, and
    the penalty is what reverses the observed sign -- exactly the pressure 5.5-F exists to add."""
    rows_a = _candidate_rows(0.5, n_real_far_alarms=0)  # far_real 0.00 -> penalty 1.00
    rows_b = _candidate_rows(1.0, n_real_far_alarms=16)  # far_real 0.40 -> penalty 0.25
    assert far_penalty(real_far_rate(rows_a, _Q), _Q) == pytest.approx(1.0)
    assert far_penalty(real_far_rate(rows_b, _Q), _Q) == pytest.approx(0.25)

    f_a = recall_fitness(rows_a, _Q)
    f_b = recall_fitness(rows_b, _Q)
    result = paired_bootstrap_delta(rows_a, rows_b, q=_Q, seed=3, n_resamples=200)
    assert result is not None
    assert result.delta_observed == pytest.approx(f_a * 1.0 - f_b * 0.25)
    # Un-penalized, B wins outright; penalized, A does. The gate now sees the reversal.
    assert f_a - f_b < 0 < result.delta_observed


def test_real_far_rows_never_reach_the_matched_fpr_threshold():
    """tau is derived from CONTROL rows only. A real_far row scoring enormously high must not
    drag tau upward -- if it did, a candidate could dodge its own penalty by inflating exactly
    the scores this axis is measuring."""
    rows = _candidate_rows(0.5, n_real_far_alarms=0)
    tau_before = matched_fpr_threshold(rows, _Q)
    inflated = rows + [
        {
            "tic_id": "D000",
            "seed": 900_000,
            "case": "real_far",
            "status": None,
            "top_score": 1e9,
            "true_period_days": None,
        }
    ]
    assert matched_fpr_threshold(inflated, _Q) == tau_before

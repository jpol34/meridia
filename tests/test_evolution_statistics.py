from __future__ import annotations

from meridia.evolution.statistics import bootstrap_recall_ci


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

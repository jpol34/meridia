from __future__ import annotations

import threading
from pathlib import Path

import yaml

from meridia.evolution.budgets import Budgets, BudgetTracker, load_budgets
from meridia.evolution.store import EvolutionStore

_REPO_ROOT = Path(__file__).resolve().parents[1]

_PRICING = {"fake-model": {"input_usd_per_1k": 1.0, "output_usd_per_1k": 1.0}}


def _store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    return s


def test_load_budgets_yaml_round_trip(tmp_path):
    path = tmp_path / "budgets.yaml"
    path.write_text(
        yaml.dump(
            {
                "max_external_spend_usd": 5.0,
                "max_storage_gb": 1.0,
                "max_candidate_runtime_seconds": 60.0,
                "max_generation_runtime_minutes": 10.0,
                "max_llm_calls_per_generation": 4,
                "llm_max_output_tokens": 1000,
            }
        )
    )
    budgets = load_budgets(path)
    assert budgets.max_external_spend_usd == 5.0
    assert budgets.llm_max_output_tokens == 1000


def test_railway_replay_budgets_config_parses_and_is_distinct_from_railway_evolve():
    """configs/budgets.railway_replay.yaml (single-candidate replay job) intentionally uses a
    different concurrency split than configs/budgets.railway.yaml (population evolve job) --
    reusing the wrong one silently misconfigures either job type."""
    replay = load_budgets(_REPO_ROOT / "configs" / "budgets.railway_replay.yaml")
    evolve = load_budgets(_REPO_ROOT / "configs" / "budgets.railway.yaml")

    assert replay.max_concurrent_candidates == 1
    assert replay.max_concurrent_evaluations_per_candidate == 24
    # Total-compute budget must comfortably exceed the local-tuned value at high concurrency, or
    # a real replay run truncates almost immediately (see the config file's own comment).
    assert replay.max_candidate_runtime_seconds > evolve.max_candidate_runtime_seconds
    assert (
        replay.max_concurrent_evaluations_per_candidate
        != evolve.max_concurrent_evaluations_per_candidate
    )


def test_every_shipped_config_ships_cpu_scaling_fixed():
    """`cpu_scaling.mode: auto` re-derives every pool width from the container's detected CPU
    budget at startup. Flipping any shipped config to it is gated on a real deploy plus the
    RUN_MODE=benchmark sweep described in configs/budgets.railway.yaml -- not on a config edit --
    so a careless flip must fail here rather than silently change a live run's concurrency (and,
    through contention against funnel.yaml's flat per_star_timeout_seconds, its promotion
    statistics)."""
    for name in ("budgets.yaml", "budgets.railway.yaml", "budgets.railway_replay.yaml"):
        budgets = load_budgets(_REPO_ROOT / "configs" / name)
        assert budgets.cpu_scaling.mode == "fixed", f"{name} ships mode={budgets.cpu_scaling.mode}"


def test_concurrency_dials_reject_zero_at_parse_time():
    """Every construction site wraps these in a defensive `max(1, ...)`, but the model itself had
    no floor -- so a `0` in YAML was representable and silently meant "1" at some sites while
    being a hard ValueError at others. Rejected where the error can name the mistake."""
    import pytest
    from pydantic import ValidationError

    for field in ("max_concurrent_candidates", "max_concurrent_evaluations_per_candidate"):
        with pytest.raises(ValidationError):
            Budgets(**{field: 0})


def test_tracker_allows_call_under_budget(tmp_path):
    store = _store(tmp_path)
    budgets = Budgets(max_external_spend_usd=10.0, max_llm_calls_per_generation=5)
    tracker = BudgetTracker(budgets, store, _PRICING)

    violation = tracker.check_before_llm_call(1, "fake-model", "a short prompt")
    assert violation is None


def test_tracker_rejects_when_call_count_exhausted(tmp_path):
    store = _store(tmp_path)
    budgets = Budgets(max_external_spend_usd=1000.0, max_llm_calls_per_generation=2)
    tracker = BudgetTracker(budgets, store, _PRICING)

    store.insert_llm_call(None, 1, "fake-model", 10, 10, 0.01)
    store.insert_llm_call(None, 1, "fake-model", 10, 10, 0.01)

    violation = tracker.check_before_llm_call(1, "fake-model", "prompt")
    assert violation is not None
    assert "max_llm_calls_per_generation" in violation.reason


def test_tracker_rejects_on_worst_case_cost_even_when_spent_so_far_is_low(tmp_path):
    """Regression test for the preflight-soundness gap found in adversarial review: checking
    only already-accumulated spend can't stop a single call from blowing the budget, since a
    call's true cost isn't known until it completes. The worst-case estimate (using
    llm_max_output_tokens) must catch this before the call is made."""
    store = _store(tmp_path)
    budgets = Budgets(
        max_external_spend_usd=0.001, max_llm_calls_per_generation=100, llm_max_output_tokens=4000
    )
    tracker = BudgetTracker(budgets, store, _PRICING)

    # Nothing spent yet -- a spend-so-far-only check would let this through.
    assert store.total_cost_usd() == 0.0

    violation = tracker.check_before_llm_call(1, "fake-model", "a prompt of some length")
    assert violation is not None
    assert "worst-case" in violation.reason


def test_tracker_scopes_already_committed_spend_to_run_id(tmp_path):
    """Regression test: a resumed run gets a new run_id per invocation but the DB is shared
    across all of them -- checking unscoped total_cost_usd() would let a prior run's spend (or a
    prior run sharing this DB) block/allow this run's very first call based on someone else's
    spend instead of its own."""
    store = _store(tmp_path)
    budgets = Budgets(
        max_external_spend_usd=0.05, max_llm_calls_per_generation=100, llm_max_output_tokens=10
    )
    tracker = BudgetTracker(budgets, store, _PRICING, run_id="run-b")

    # A different run already spent right up against the budget -- must not count against run-b.
    store.insert_llm_call(None, 1, "fake-model", 1000, 0, 0.04, "run-a")

    violation = tracker.check_before_llm_call(1, "fake-model", "a short prompt")
    assert violation is None


def test_release_reservation_returns_to_zero_after_matching_reserve(tmp_path):
    store = _store(tmp_path)
    budgets = Budgets(max_external_spend_usd=1000.0, max_llm_calls_per_generation=100)
    tracker = BudgetTracker(budgets, store, _PRICING)

    tracker.check_before_llm_call(1, "fake-model", "a prompt")
    assert tracker._reserved_cost > 0.0
    assert tracker._reserved_calls_by_generation[1] == 1

    tracker.release_reservation(1, "fake-model", "a prompt")
    assert tracker._reserved_cost == 0.0
    assert tracker._reserved_calls_by_generation[1] == 0


def test_reservation_prevents_concurrent_overshoot_of_call_cap(tmp_path):
    """Regression/design test for `evolve`'s within-generation concurrency: without reserving
    in-flight calls, N threads could all pass check_before_llm_call before any of their cost was
    committed to the store, overshooting max_llm_calls_per_generation by up to N-1. Confirm that
    with the reservation in place, no more than max_llm_calls_per_generation callers ever get a
    clean pass, even when many threads race to check at the same instant."""
    store = _store(tmp_path)
    budgets = Budgets(max_external_spend_usd=1000.0, max_llm_calls_per_generation=5)
    tracker = BudgetTracker(budgets, store, _PRICING)

    n_threads = 20
    allowed = []
    allowed_lock = threading.Lock()
    start_barrier = threading.Barrier(n_threads)

    def _worker():
        start_barrier.wait()  # maximize actual concurrent contention on check_before_llm_call
        violation = tracker.check_before_llm_call(1, "fake-model", "prompt")
        if violation is None:
            with allowed_lock:
                allowed.append(True)
            # Real usage order (loop.py): release the reservation BEFORE committing the real
            # cost, not after -- committing first would leave a window where the same call is
            # simultaneously reserved AND committed, double-counting it and causing spurious
            # rejections for other in-flight candidates (this was caught by this very test
            # failing when it had the order backwards).
            tracker.release_reservation(1, "fake-model", "prompt")
            store.insert_llm_call(None, 1, "fake-model", 10, 10, 0.01)

    threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(allowed) == budgets.max_llm_calls_per_generation
    assert store.total_llm_calls_this_generation(1) == budgets.max_llm_calls_per_generation


def test_check_after_generation_flags_overrun():
    budgets = Budgets(max_generation_runtime_minutes=1.0)
    tracker = BudgetTracker(budgets, store=None, pricing=_PRICING)  # store unused by this check

    assert tracker.check_after_generation(0.5) is None
    violation = tracker.check_after_generation(2.0)
    assert violation is not None
    assert "max_generation_runtime_minutes" in violation.reason

"""`evolution/concurrency.py::resolve_concurrency`.

Two properties carry most of the weight here:

1. Under `mode="fixed"` -- what all three shipped configs use -- the config scalars come back
   verbatim AND the `CpuBudget` is never read at all. That is what makes this whole change a
   behavior no-op on merge, so it is proved with an object that raises on attribute access rather
   than asserted by inspection.
2. Under `mode="auto"`, `max_concurrent_evaluations_per_candidate` can only ever go DOWN. It is
   the one dial that is not output-neutral (more contention inflates in-worker `elapsed_seconds`,
   which pushes real evaluations past funnel.yaml's flat 20s timeout, which turns them into
   `crashed` rows feeding the promotion statistics), so "detection cannot raise it" is a
   correctness property, not a preference.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import NonCallableMock

import pytest

from meridia.evolution.budgets import Budgets, CpuScaling, load_budgets
from meridia.evolution.concurrency import CPU_SCALING_ENV_VAR, resolve_concurrency
from meridia.utils.cpu import CpuBudget

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SHIPPED_CONFIGS = (
    "budgets.yaml",
    "budgets.railway.yaml",
    "budgets.railway_replay.yaml",
)


@pytest.fixture(autouse=True)
def _no_ambient_env_override(monkeypatch):
    monkeypatch.delenv(CPU_SCALING_ENV_VAR, raising=False)


def _cpu(usable: int) -> CpuBudget:
    return CpuBudget(
        usable=usable,
        os_cpu_count=usable,
        cgroup_quota=None,
        affinity_count=None,
        env_override=None,
        source="os_cpu_count",
    )


class _ExplodingCpuBudget:
    """Raises on ANY attribute read. Passed where a `CpuBudget` is expected, to prove fixed mode
    does not consult it -- a `NonCallableMock(spec=CpuBudget)` would silently hand back a Mock for
    `.usable` and let a stray read pass unnoticed."""

    def __getattribute__(self, name):  # noqa: D105
        raise AssertionError(f"fixed mode must not read CpuBudget.{name}")


# --- fixed mode ------------------------------------------------------------------------------


@pytest.mark.parametrize("config_name", _SHIPPED_CONFIGS)
@pytest.mark.parametrize("usable", [1, 8, 64])
def test_fixed_mode_returns_config_scalars_verbatim_for_every_shipped_config(config_name, usable):
    """All three shipped configs must be inert under this change, at any detected CPU count.

    The `mode == "fixed"` assertion is deliberate and load-bearing: flipping any of these to
    `auto` is a gated decision requiring a real benchmark sweep (see budgets.railway.yaml's own
    comment), so a careless flip should fail here rather than in production.
    """
    budgets = load_budgets(_REPO_ROOT / "configs" / config_name)
    assert budgets.cpu_scaling.mode == "fixed", (
        f"{config_name} ships mode={budgets.cpu_scaling.mode!r} -- flipping a shipped config to "
        "auto is gated on a real deploy plus a RUN_MODE=benchmark sweep, not a config edit"
    )

    resolved = resolve_concurrency(budgets, population=8, cpu=_cpu(usable))

    assert resolved.mode == "fixed"
    assert resolved.max_concurrent_candidates == budgets.max_concurrent_candidates
    assert (
        resolved.max_concurrent_evaluations_per_candidate
        == budgets.max_concurrent_evaluations_per_candidate
    )
    assert resolved.bootstrap_workers == budgets.max_concurrent_candidates
    # NOT ensure_baseline_rows' own bare-function default of 1 -- that default exists for callers
    # that don't care about parallelizing at all, not for a real evolve run. Before this module
    # existed, `evolve --workers` itself defaulted to `os.cpu_count() or 4` (main.py), so a caller
    # that passes no override here (run_evolve_job.sh now omits --workers when EVOLVE_WORKERS is
    # unset) must land on that same value, or "fixed mode is a behavior no-op" is false for anyone
    # who doesn't pin an explicit worker count -- which is exactly what happened live on Railway.
    assert resolved.baseline_workers == (os.cpu_count() or 4)


def test_fixed_mode_never_reads_the_cpu_budget():
    budgets = Budgets(max_concurrent_candidates=4, max_concurrent_evaluations_per_candidate=2)

    resolved = resolve_concurrency(budgets, population=8, cpu=_ExplodingCpuBudget())

    assert resolved.max_concurrent_candidates == 4
    assert resolved.max_concurrent_evaluations_per_candidate == 2


def test_fixed_mode_with_a_spec_mock_makes_no_calls():
    """Belt-and-braces on the same property, from the other direction: a spec'd mock records
    every attribute touch, so `mock_calls` staying empty is independent evidence."""
    budgets = Budgets()
    cpu = NonCallableMock(spec=CpuBudget)

    resolve_concurrency(budgets, population=4, cpu=cpu)

    assert cpu.mock_calls == []


def test_fixed_mode_honours_an_explicit_baseline_workers_override():
    resolved = resolve_concurrency(
        Budgets(), population=4, cpu=_cpu(32), baseline_workers_override=17
    )

    assert resolved.baseline_workers == 17


@pytest.mark.parametrize("override", [0, -3, None])
def test_zero_or_negative_baseline_override_is_treated_as_unset(override):
    """Nobody means "run the baseline pass with no workers" -- honoring a literal 0 would build a
    zero-wide pool. Falls back to os.cpu_count() or 4, not a literal 1 -- see the shipped-config
    test above for why."""
    resolved = resolve_concurrency(
        Budgets(), population=4, cpu=_cpu(32), baseline_workers_override=override
    )

    assert resolved.baseline_workers == (os.cpu_count() or 4)


# --- auto mode: the dangerous knob -----------------------------------------------------------


def _auto_budgets(**scaling) -> Budgets:
    return Budgets(
        max_concurrent_candidates=scaling.pop("candidates", 8),
        max_concurrent_evaluations_per_candidate=scaling.pop("evals", 4),
        cpu_scaling=CpuScaling(mode="auto", **scaling),
    )


@pytest.mark.parametrize("usable", [1, 2, 8, 32, 64, 256])
def test_auto_mode_never_raises_evals_per_candidate_above_the_configured_value(usable):
    """No CPU budget, however large, may raise this knob. Contention inflates the in-worker
    `elapsed_seconds` that funnel.yaml's flat per_star_timeout_seconds judges, so raising it
    changes promotion statistics, not just wall clock."""
    budgets = _auto_budgets(evals=4, reserved_cpus=0)

    resolved = resolve_concurrency(budgets, population=8, cpu=_cpu(usable))

    assert resolved.max_concurrent_evaluations_per_candidate <= 4


def test_auto_mode_clamps_evals_to_the_benchmark_validated_ceiling():
    budgets = _auto_budgets(evals=8, benchmark_validated_evals_per_candidate=4, reserved_cpus=0)

    resolved = resolve_concurrency(budgets, population=8, cpu=_cpu(128))

    assert resolved.max_concurrent_evaluations_per_candidate == 4


def test_benchmark_validated_ceiling_is_a_cap_not_a_target():
    """A validated ceiling of 8 does not license raising a configured 2 up to it."""
    budgets = _auto_budgets(evals=2, benchmark_validated_evals_per_candidate=8, reserved_cpus=0)

    resolved = resolve_concurrency(budgets, population=8, cpu=_cpu(128))

    assert resolved.max_concurrent_evaluations_per_candidate == 2


# --- auto mode: the output-invariant knobs ---------------------------------------------------


def test_auto_mode_candidates_never_exceed_population():
    budgets = _auto_budgets(candidates=32, evals=1, reserved_cpus=0)

    resolved = resolve_concurrency(budgets, population=3, cpu=_cpu(64))

    assert resolved.max_concurrent_candidates == 3


def test_auto_mode_candidates_never_exceed_the_configured_ceiling():
    budgets = _auto_budgets(candidates=4, evals=1, reserved_cpus=0)

    resolved = resolve_concurrency(budgets, population=64, cpu=_cpu(64))

    assert resolved.max_concurrent_candidates == 4


def test_auto_mode_scales_candidates_with_the_cpu_budget():
    budgets = _auto_budgets(candidates=16, evals=2, reserved_cpus=2)

    resolved = resolve_concurrency(budgets, population=16, cpu=_cpu(34))

    assert resolved.max_concurrent_evaluations_per_candidate == 2
    assert resolved.max_concurrent_candidates == 16  # (34-2)//2


def test_reserved_cpus_and_utilization_shrink_the_budget():
    budgets = _auto_budgets(candidates=64, evals=1, reserved_cpus=2, utilization=0.5)

    resolved = resolve_concurrency(budgets, population=64, cpu=_cpu(34))

    assert resolved.max_concurrent_candidates == 16  # int((34-2) * 0.5)


def test_bootstrap_workers_track_population_not_candidate_width():
    """The bootstrap fans out over promotion CHALLENGERS -- bounded by `population`, not by how
    many candidates happened to be evaluated concurrently. Coupling it to `candidates` would be an
    arbitrary constraint that happens to be smaller."""
    budgets = _auto_budgets(candidates=2, evals=1, reserved_cpus=0)

    resolved = resolve_concurrency(budgets, population=12, cpu=_cpu(32))

    assert resolved.max_concurrent_candidates == 2
    assert resolved.bootstrap_workers == 12


def test_bootstrap_workers_are_capped_by_the_cpu_budget():
    budgets = _auto_budgets(candidates=2, evals=1, reserved_cpus=0)

    resolved = resolve_concurrency(budgets, population=64, cpu=_cpu(6))

    assert resolved.bootstrap_workers == 6


# --- auto mode: max_total_workers ------------------------------------------------------------


def test_max_total_workers_sheds_candidates_before_touching_evals():
    """Candidate width is output-invariant; evals-per-candidate is not. So the clamp spends the
    cheap axis first."""
    budgets = _auto_budgets(candidates=16, evals=4, reserved_cpus=0, max_total_workers=20)

    resolved = resolve_concurrency(budgets, population=16, cpu=_cpu(128))

    assert resolved.max_concurrent_evaluations_per_candidate == 4, "evals lowered too eagerly"
    assert resolved.max_concurrent_candidates == 5
    assert resolved.max_concurrent_candidates * 4 <= 20


def test_max_total_workers_only_lowers_evals_once_candidates_bottom_out():
    budgets = _auto_budgets(candidates=8, evals=6, reserved_cpus=0, max_total_workers=3)

    resolved = resolve_concurrency(budgets, population=8, cpu=_cpu(128))

    assert resolved.max_concurrent_candidates == 1
    assert resolved.max_concurrent_evaluations_per_candidate == 3


@pytest.mark.parametrize("total", [1, 2, 3, 7, 20, 48])
@pytest.mark.parametrize("usable", [1, 4, 64])
def test_max_total_workers_is_always_respected(total, usable):
    budgets = _auto_budgets(candidates=16, evals=4, reserved_cpus=0, max_total_workers=total)

    resolved = resolve_concurrency(budgets, population=16, cpu=_cpu(usable))

    product = resolved.max_concurrent_candidates * resolved.max_concurrent_evaluations_per_candidate
    assert product <= total


# --- auto mode: the >= 1 floor ---------------------------------------------------------------


@pytest.mark.parametrize("usable", [1, 2, 3])
@pytest.mark.parametrize("reserved", [0, 2, 8])
@pytest.mark.parametrize("utilization", [0.01, 0.5, 1.0])
def test_every_resolved_field_is_at_least_one(usable, reserved, utilization):
    """`ThreadPoolExecutor(max_workers=0)` is a hard ValueError, so a starved CPU budget must
    degrade to fully serial rather than to a crash at startup."""
    budgets = _auto_budgets(
        candidates=8, evals=4, reserved_cpus=reserved, utilization=utilization, max_total_workers=1
    )

    resolved = resolve_concurrency(budgets, population=8, cpu=_cpu(usable))

    assert resolved.baseline_workers >= 1
    assert resolved.max_concurrent_candidates >= 1
    assert resolved.max_concurrent_evaluations_per_candidate >= 1
    assert resolved.bootstrap_workers >= 1


def test_auto_mode_baseline_workers_default_to_the_cpu_budget():
    budgets = _auto_budgets(candidates=8, evals=1, reserved_cpus=2)

    resolved = resolve_concurrency(budgets, population=8, cpu=_cpu(34))

    assert resolved.baseline_workers == 32


def test_auto_mode_still_honours_an_explicit_baseline_override():
    budgets = _auto_budgets(candidates=8, evals=1, reserved_cpus=0)

    resolved = resolve_concurrency(budgets, population=8, cpu=_cpu(64), baseline_workers_override=5)

    assert resolved.baseline_workers == 5


# --- mode override via the environment -------------------------------------------------------


def test_env_var_flips_a_fixed_config_to_auto(monkeypatch):
    """The Phase-2 flip mechanism. Without this the follow-up would need a redeploy."""
    monkeypatch.setenv(CPU_SCALING_ENV_VAR, "auto")
    budgets = Budgets(
        max_concurrent_candidates=32,
        max_concurrent_evaluations_per_candidate=4,
        cpu_scaling=CpuScaling(mode="fixed", reserved_cpus=0),
    )

    resolved = resolve_concurrency(budgets, population=32, cpu=_cpu(8))

    assert resolved.mode == "auto"
    assert resolved.max_concurrent_candidates == 2  # 8 // 4, not the configured 32


def test_env_var_flips_an_auto_config_back_to_fixed(monkeypatch):
    """The rollback direction, which matters more: a bad auto flip is undone with a service
    variable rather than a redeploy."""
    monkeypatch.setenv(CPU_SCALING_ENV_VAR, "fixed")
    budgets = Budgets(
        max_concurrent_candidates=8,
        max_concurrent_evaluations_per_candidate=4,
        cpu_scaling=CpuScaling(mode="auto", reserved_cpus=0),
    )

    resolved = resolve_concurrency(budgets, population=32, cpu=_ExplodingCpuBudget())

    assert resolved.mode == "fixed"
    assert resolved.max_concurrent_candidates == 8
    assert resolved.max_concurrent_evaluations_per_candidate == 4


@pytest.mark.parametrize("raw", ["", "AUTO", "yes", "1", "fixed "])
def test_invalid_env_mode_falls_back_to_the_config(monkeypatch, raw):
    """A mistyped variable must not silently select a mode nobody asked for."""
    monkeypatch.setenv(CPU_SCALING_ENV_VAR, raw)
    budgets = Budgets(cpu_scaling=CpuScaling(mode="auto", reserved_cpus=0))

    assert resolve_concurrency(budgets, population=4, cpu=_cpu(8)).mode == "auto"


def test_notes_record_where_the_mode_came_from(monkeypatch):
    monkeypatch.setenv(CPU_SCALING_ENV_VAR, "auto")
    budgets = Budgets(cpu_scaling=CpuScaling(mode="fixed", reserved_cpus=0))

    resolved = resolve_concurrency(budgets, population=4, cpu=_cpu(8))

    assert any(CPU_SCALING_ENV_VAR in note for note in resolved.notes)

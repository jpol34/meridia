"""`utils/cpu.py::detect_cpu_budget`.

Every cgroup case builds a synthetic tree under `tmp_path` and repoints the module's path
constants at it -- the real `/proc` and `/sys/fs/cgroup` are never touched, so these run
identically on the win32 dev box (where neither exists) and in a Linux container.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from meridia.utils import cpu as cpu_module
from meridia.utils.cpu import CPU_BUDGET_ENV_VAR, detect_cpu_budget


@pytest.fixture(autouse=True)
def _isolated_signals(monkeypatch, tmp_path):
    """Neutralises every ambient signal so each test opts INTO exactly the ones it is about.

    Without this, a real cgroup on a Linux CI box or the host's own core count would leak into
    the result and make failures depend on where the suite happens to run.
    """
    monkeypatch.delenv(CPU_BUDGET_ENV_VAR, raising=False)
    # Point at an empty dir: no /proc/self/cgroup, so the whole cgroup branch is off by default.
    monkeypatch.setattr(cpu_module, "PROC_SELF_CGROUP", tmp_path / "nonexistent" / "cgroup")
    monkeypatch.setattr(cpu_module, "CGROUP_ROOT", tmp_path / "nonexistent" / "sys_fs_cgroup")
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _setup_v2(monkeypatch, tmp_path, rel_path: str, cpu_max_by_dir: dict[str, str]):
    """Builds a cgroup v2 tree. Keys of `cpu_max_by_dir` are paths relative to the mount root
    ("" = the root itself); values are `cpu.max` file contents."""
    proc = tmp_path / "proc_self_cgroup"
    _write(proc, f"0::{rel_path}\n")
    root = tmp_path / "sys_fs_cgroup"
    for rel, contents in cpu_max_by_dir.items():
        _write(root / rel / "cpu.max" if rel else root / "cpu.max", contents)
    monkeypatch.setattr(cpu_module, "PROC_SELF_CGROUP", proc)
    monkeypatch.setattr(cpu_module, "CGROUP_ROOT", root)


def _setup_v1(monkeypatch, tmp_path, proc_lines: str, mount_name: str, quotas_by_dir: dict):
    proc = tmp_path / "proc_self_cgroup"
    _write(proc, proc_lines)
    root = tmp_path / "sys_fs_cgroup"
    for rel, (quota, period) in quotas_by_dir.items():
        base = root / mount_name / rel if rel else root / mount_name
        _write(base / "cpu.cfs_quota_us", f"{quota}\n")
        _write(base / "cpu.cfs_period_us", f"{period}\n")
    monkeypatch.setattr(cpu_module, "PROC_SELF_CGROUP", proc)
    monkeypatch.setattr(cpu_module, "CGROUP_ROOT", root)


# --- cgroup v2 -----------------------------------------------------------------------------


def test_v2_ancestor_quota_wins_when_leaf_is_unlimited(monkeypatch, tmp_path):
    """The case a naive "read the leaf's cpu.max and stop" reader gets wrong.

    v2 delegates limits down the tree: a leaf cgroup routinely says `max` while a parent slice
    enforces the real quota. Reading only the leaf reports "unlimited" for a container that is in
    fact capped at 4 CPUs -- i.e. exactly the oversubscription this module exists to prevent, but
    now with a confident number attached.
    """
    _setup_v2(
        monkeypatch,
        tmp_path,
        "/system.slice/evolve.service",
        {
            "": "max 100000",
            "system.slice": "400000 100000",  # the real cap: 4 CPUs, two levels up
            "system.slice/evolve.service": "max 100000",
        },
    )

    budget = detect_cpu_budget()

    assert budget.usable == 4
    assert budget.source == "cgroup_v2"
    assert budget.cgroup_quota == pytest.approx(4.0)


def test_v2_fractional_quota_floors_to_one(monkeypatch, tmp_path):
    """Half a CPU is still one runnable worker -- floor, never round to zero."""
    _setup_v2(monkeypatch, tmp_path, "/x", {"x": "50000 100000"})

    budget = detect_cpu_budget()

    assert budget.cgroup_quota == pytest.approx(0.5)
    assert budget.usable == 1


def test_v2_integer_quota(monkeypatch, tmp_path):
    _setup_v2(monkeypatch, tmp_path, "/x", {"x": "800000 100000"})

    budget = detect_cpu_budget()

    assert budget.usable == 8
    assert budget.source == "cgroup_v2"


def test_v2_all_levels_unlimited_falls_through_to_os_cpu_count(monkeypatch, tmp_path):
    _setup_v2(monkeypatch, tmp_path, "/x", {"": "max 100000", "x": "max 100000"})

    budget = detect_cpu_budget()

    assert budget.cgroup_quota is None
    assert budget.usable == 16
    assert budget.source == "os_cpu_count"


# --- cgroup v1 -----------------------------------------------------------------------------


def test_v1_unlimited_quota_of_minus_one_does_not_collapse_to_one(monkeypatch, tmp_path):
    """Regression guard for the original `-1` arithmetic bug.

    `cfs_quota_us == -1` means UNLIMITED. Dividing it by the period yields -0.00001, which is
    "smaller" than every other signal and floors to `usable=1` -- silently serialising a
    16-core box on the strength of a sentinel value read as data.
    """
    _setup_v1(
        monkeypatch,
        tmp_path,
        "4:cpu,cpuacct:/x\n",
        "cpu,cpuacct",
        {"x": (-1, 100000)},
    )

    budget = detect_cpu_budget()

    assert budget.cgroup_quota is None
    assert budget.usable == 16
    assert budget.source == "os_cpu_count"


def test_v1_controller_field_matches_exact_cpu_token_not_substring(monkeypatch, tmp_path):
    """`cpu,cpuacct` contains the cpu controller; `cpuset` and `cpuacct` alone do not.

    A substring test would happily match `cpuset`'s line and then read a quota from a path that
    belongs to an entirely different hierarchy.
    """
    proc = tmp_path / "proc_self_cgroup"
    _write(proc, "9:cpuset:/wrong\n4:cpu,cpuacct:/right\n11:cpuacct:/alsowrong\n")
    root = tmp_path / "sys_fs_cgroup"
    _write(root / "cpu,cpuacct" / "right" / "cpu.cfs_quota_us", "300000\n")
    _write(root / "cpu,cpuacct" / "right" / "cpu.cfs_period_us", "100000\n")
    # Planted where a substring match on `cpuset` would look, at a deliberately different value.
    _write(root / "cpu,cpuacct" / "wrong" / "cpu.cfs_quota_us", "100000\n")
    _write(root / "cpu,cpuacct" / "wrong" / "cpu.cfs_period_us", "100000\n")
    monkeypatch.setattr(cpu_module, "PROC_SELF_CGROUP", proc)
    monkeypatch.setattr(cpu_module, "CGROUP_ROOT", root)

    budget = detect_cpu_budget()

    assert budget.usable == 3, "read the cpuset/cpuacct line's path instead of the cpu one"


def test_v1_standalone_cpu_mount_dir(monkeypatch, tmp_path):
    _setup_v1(monkeypatch, tmp_path, "4:cpu:/x\n", "cpu", {"x": (200000, 100000)})

    budget = detect_cpu_budget()

    assert budget.usable == 2
    assert budget.source == "cgroup_v1"


def test_v1_comounted_cpu_cpuacct_mount_dir(monkeypatch, tmp_path):
    """The controller line names the path, not the mount dir -- the mount can be either
    `/sys/fs/cgroup/cpu/` or the co-mounted `/sys/fs/cgroup/cpu,cpuacct/`, so both are checked."""
    _setup_v1(monkeypatch, tmp_path, "4:cpu,cpuacct:/x\n", "cpu,cpuacct", {"x": (200000, 100000)})

    budget = detect_cpu_budget()

    assert budget.usable == 2
    assert budget.source == "cgroup_v1"


def test_v1_ancestor_quota_wins_when_leaf_is_unlimited(monkeypatch, tmp_path):
    _setup_v1(
        monkeypatch,
        tmp_path,
        "4:cpu:/parent/leaf\n",
        "cpu",
        {"parent": (600000, 100000), "parent/leaf": (-1, 100000)},
    )

    budget = detect_cpu_budget()

    assert budget.usable == 6


# --- affinity (the cpuset proxy) -------------------------------------------------------------


def test_affinity_narrower_than_cgroup_quota_wins(monkeypatch, tmp_path):
    """`sched_getaffinity` IS the cpuset signal: a cpuset-narrowed container shows up as a smaller
    affinity mask, which is why there is no separate cpuset.cpus reader."""
    _setup_v2(monkeypatch, tmp_path, "/x", {"x": "800000 100000"})  # 8 CPUs of quota
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2}, raising=False)

    budget = detect_cpu_budget()

    assert budget.usable == 3
    assert budget.source == "affinity"
    assert budget.affinity_count == 3
    assert budget.cgroup_quota == pytest.approx(8.0)


def test_cgroup_quota_narrower_than_affinity_wins(monkeypatch, tmp_path):
    _setup_v2(monkeypatch, tmp_path, "/x", {"x": "200000 100000"})  # 2 CPUs of quota
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(12)), raising=False)

    budget = detect_cpu_budget()

    assert budget.usable == 2
    assert budget.source == "cgroup_v2"
    assert budget.affinity_count == 12


def test_windows_style_missing_sched_getaffinity_falls_back(monkeypatch):
    """Executes the fallback branch rather than skipping it.

    The autouse fixture already deletes the attribute (win32 has no `sched_getaffinity`), so a
    skipif here would mean this branch is never exercised at all on the platform where it is
    ALWAYS the one taken.
    """
    assert not hasattr(os, "sched_getaffinity")

    budget = detect_cpu_budget()

    assert budget.affinity_count is None
    assert budget.usable == 16
    assert budget.source == "os_cpu_count"


def test_sched_getaffinity_raising_oserror_is_dropped(monkeypatch):
    def _boom(_pid):
        raise OSError("not permitted")

    monkeypatch.setattr(os, "sched_getaffinity", _boom, raising=False)

    budget = detect_cpu_budget()

    assert budget.affinity_count is None
    assert budget.usable == 16


# --- degenerate inputs -----------------------------------------------------------------------


def test_missing_cgroup_files_fall_through_cleanly(monkeypatch, tmp_path):
    """/proc/self/cgroup names a path whose cpu.max does not exist -- an OSError per read."""
    _setup_v2(monkeypatch, tmp_path, "/x", {})

    budget = detect_cpu_budget()

    assert budget.cgroup_quota is None
    assert budget.usable == 16


def test_malformed_cgroup_content_falls_through_cleanly(monkeypatch, tmp_path):
    _setup_v2(monkeypatch, tmp_path, "/x", {"x": "not-a-number alsonot\n"})

    budget = detect_cpu_budget()

    assert budget.cgroup_quota is None
    assert budget.usable == 16


def test_zero_period_is_ignored_rather_than_dividing_by_zero(monkeypatch, tmp_path):
    _setup_v2(monkeypatch, tmp_path, "/x", {"x": "400000 0\n"})

    budget = detect_cpu_budget()

    assert budget.cgroup_quota is None
    assert budget.usable == 16


# --- env override --------------------------------------------------------------------------


def test_env_override_short_circuits_every_other_signal(monkeypatch, tmp_path):
    _setup_v2(monkeypatch, tmp_path, "/x", {"x": "6400000 100000"})  # 64 CPUs
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setenv(CPU_BUDGET_ENV_VAR, "3")

    budget = detect_cpu_budget()

    assert budget.usable == 3
    assert budget.source == "env"
    assert budget.env_override == 3


def test_env_override_may_exceed_detected_signals(monkeypatch):
    """An operator override is an override, not a third ceiling to `min` against -- the whole
    point is to say something detection could not work out on its own."""
    monkeypatch.setenv(CPU_BUDGET_ENV_VAR, "48")

    assert detect_cpu_budget().usable == 48


@pytest.mark.parametrize("raw", ["abc", "0", "-4", "", "2.5"])
def test_invalid_env_override_is_ignored_not_raised(monkeypatch, raw):
    """A typo in a Railway service variable must not crash a run that would otherwise have
    auto-detected a perfectly good value."""
    monkeypatch.setenv(CPU_BUDGET_ENV_VAR, raw)

    budget = detect_cpu_budget()

    assert budget.env_override is None
    assert budget.usable == 16
    assert budget.source == "os_cpu_count"


def test_no_signals_at_all_yields_one(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: None)

    budget = detect_cpu_budget()

    assert budget.usable == 1
    assert budget.source == "fallback"
    assert budget.os_cpu_count is None

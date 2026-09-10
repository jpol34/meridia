"""Detects how many CPUs this process may actually use.

`os.cpu_count()` reports the HOST's core count from inside a container, not the plan's vCPU
limit -- so sizing process pools from it silently oversubscribes a Railway job (see
`evolution/loop.py`'s "CPU inventory" log line, which exists precisely because that discrepancy
was suspected but unmeasured). This module answers the narrower, checkable question: what is the
hard ceiling on concurrently-runnable threads of execution for THIS process?

It reports the machine's hard limit ONLY. Reserving cores for the orchestrator, applying a
utilization fraction, or deciding how to split the budget across pools is policy, not detection,
and lives in `evolution/concurrency.py::resolve_concurrency`. Keeping the two apart means the
detection half is testable against synthetic cgroup trees with no reference to any budget config.

Signals, all independent and all optional:

* `MERIDIA_CPU_BUDGET` -- an explicit operator override. Short-circuits everything else.
* `os.cpu_count()` -- host/logical core count.
* `os.sched_getaffinity(0)` -- the CPUs this process is actually allowed to run on. This is also
  the cpuset proxy: a cpuset-narrowed container shows up here as a smaller affinity mask, so
  there is deliberately no separate `cpuset.cpus` reader. Absent on Windows (this repo's tests
  run on win32), so it is `hasattr`-guarded.
* cgroup CPU quota -- v2 `cpu.max` or v1 `cpu.cfs_quota_us`/`cpu.cfs_period_us`, minimised across
  the WHOLE ancestor chain, not just the leaf: v2 delegates limits, so a leaf cgroup can say
  `max` while a parent slice enforces a real quota. Reading only the leaf reports "unlimited" for
  a genuinely capped container.

Every filesystem read is best-effort: a missing or malformed file drops that signal, it never
raises. On a non-Linux box `/proc/self/cgroup` simply doesn't exist and the whole cgroup branch
returns `None` through the OSError path, leaving `os.cpu_count()` as the answer.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

#: Overridden by tests to point at a synthetic cgroup tree under `tmp_path`. Module-level rather
#: than a function argument so production callers never have to know these exist.
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")

CPU_BUDGET_ENV_VAR = "MERIDIA_CPU_BUDGET"

#: A cgroup v1 cpu controller is mounted either on its own or co-mounted with cpuacct. Both are
#: checked; in practice exactly one exists.
_V1_MOUNT_NAMES = ("cpu", "cpu,cpuacct")


@dataclass(frozen=True)
class CpuBudget:
    """The hard CPU ceiling for this process, plus every raw signal that fed it.

    The raw fields are kept (rather than just `usable`) so a deploy log can show WHY a number was
    chosen -- "usable=4 because cgroup_v2 said 4 while the host has 32" is actionable; a bare
    `usable=4` is not.
    """

    usable: int
    os_cpu_count: int | None
    cgroup_quota: float | None
    affinity_count: int | None
    env_override: int | None
    source: str  # "env" | "cgroup_v2" | "cgroup_v1" | "affinity" | "os_cpu_count" | "fallback"

    def describe(self) -> str:
        return (
            f"usable={self.usable} source={self.source} os_cpu_count={self.os_cpu_count} "
            f"cgroup_quota={self.cgroup_quota} affinity={self.affinity_count} "
            f"env_override={self.env_override}"
        )


def _parse_env_override() -> int | None:
    """`MERIDIA_CPU_BUDGET`, or None if unset/unparseable/below 1.

    Deliberately forgiving: a typo in a Railway service variable must not crash an `evolve` run
    that would otherwise have auto-detected a perfectly good value. An ignored override is
    visible in the startup log (`CpuBudget.env_override` stays None), which is enough.
    """
    raw = os.environ.get(CPU_BUDGET_ENV_VAR)
    if raw is None:
        return None
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 1 else None


def _read_cgroup_paths() -> tuple[str | None, str | None]:
    """Parses `/proc/self/cgroup` into `(v2_path, v1_cpu_path)`, either of which may be None.

    v2 emits a single `0::<path>` line. v1 emits one `<id>:<controllers>:<path>` line per
    hierarchy; the cpu controller is found by exact token match after splitting the controller
    field on commas -- a substring test would wrongly match `cpuacct` and `cpuset`, which have
    entirely unrelated paths.
    """
    try:
        text = PROC_SELF_CGROUP.read_text()
    except (OSError, ValueError):
        return (None, None)

    v2_path: str | None = None
    v1_path: str | None = None
    for line in text.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy_id, controllers, path = parts
        if hierarchy_id == "0" and controllers == "":
            v2_path = path
        elif "cpu" in [c for c in controllers.split(",") if c]:
            v1_path = path
    return (v2_path, v1_path)


def _ancestor_dirs(mount: Path, relative_path: str) -> list[Path]:
    """The cgroup directory chain from the leaf up to (and including) the mount root."""
    parts = [p for p in relative_path.strip().lstrip("/").split("/") if p not in ("", ".")]
    chain = [mount]
    current = mount
    for part in parts:
        current = current / part
        chain.append(current)
    return list(reversed(chain))


def _v2_quota(relative_path: str) -> float | None:
    """Min `cpu.max` quota/period across the ancestor chain, or None if every level is `max`."""
    quotas: list[float] = []
    for directory in _ancestor_dirs(CGROUP_ROOT, relative_path):
        try:
            fields = (directory / "cpu.max").read_text().split()
            if len(fields) < 2 or fields[0] == "max":
                continue
            quota = float(fields[0])
            period = float(fields[1])
        except (OSError, ValueError):
            continue
        if period > 0 and quota > 0:
            quotas.append(quota / period)
    return min(quotas) if quotas else None


def _v1_quota(relative_path: str) -> float | None:
    """Min `cfs_quota_us/cfs_period_us` across the ancestor chain of whichever cpu mount exists.

    `cfs_quota_us == -1` means unlimited at that level and is SKIPPED, not divided -- computing
    `-1/period` there yields a negative "quota" that floors to a bogus `usable=1`, which is the
    original bug this guard exists for.
    """
    quotas: list[float] = []
    for mount_name in _V1_MOUNT_NAMES:
        mount = CGROUP_ROOT / mount_name
        for directory in _ancestor_dirs(mount, relative_path):
            try:
                quota = float((directory / "cpu.cfs_quota_us").read_text().strip())
                period = float((directory / "cpu.cfs_period_us").read_text().strip())
            except (OSError, ValueError):
                continue
            if quota <= 0 or period <= 0:
                continue
            quotas.append(quota / period)
    return min(quotas) if quotas else None


def _cgroup_effective_quota() -> tuple[float | None, str | None]:
    """`(quota_in_cpus, "cgroup_v2" | "cgroup_v1")`, or `(None, None)` when uncapped/unreadable."""
    v2_path, v1_path = _read_cgroup_paths()
    if v2_path is not None:
        quota = _v2_quota(v2_path)
        if quota is not None:
            return (quota, "cgroup_v2")
    if v1_path is not None:
        quota = _v1_quota(v1_path)
        if quota is not None:
            return (quota, "cgroup_v1")
    return (None, None)


def _affinity_count() -> int | None:
    """CPUs this process may be scheduled on -- the cpuset-narrowing signal. None on Windows."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    try:
        return len(os.sched_getaffinity(0))
    except OSError:
        return None


def detect_cpu_budget() -> CpuBudget:
    """The hard CPU ceiling for this process: `min` of every signal that reported one.

    `min`, not `max` or an average, because each signal is an independent CEILING -- a 32-core
    host with a 4-CPU cgroup quota gives you 4, and pretending otherwise is exactly the
    oversubscription this module exists to prevent. Fractional quotas floor (a 0.5-CPU quota is
    still one runnable worker), and the result is never below 1.
    """
    env_override = _parse_env_override()
    os_cpu_count = os.cpu_count()

    if env_override is not None:
        return CpuBudget(
            usable=env_override,
            os_cpu_count=os_cpu_count,
            cgroup_quota=None,
            affinity_count=None,
            env_override=env_override,
            source="env",
        )

    cgroup_quota, cgroup_source = _cgroup_effective_quota()
    affinity_count = _affinity_count()

    # Ordered so that a tie resolves to the most specific signal: an explicit cgroup quota is a
    # stronger statement about intent than an affinity mask, which in turn beats the host's raw
    # core count.
    signals: list[tuple[float, str]] = []
    if cgroup_quota is not None and cgroup_quota > 0:
        signals.append((float(cgroup_quota), cgroup_source or "cgroup_v2"))
    if affinity_count is not None and affinity_count > 0:
        signals.append((float(affinity_count), "affinity"))
    if os_cpu_count is not None and os_cpu_count > 0:
        signals.append((float(os_cpu_count), "os_cpu_count"))

    if signals:
        raw, source = min(signals, key=lambda pair: pair[0])
    else:
        raw, source = 1.0, "fallback"

    return CpuBudget(
        usable=max(1, math.floor(raw)),
        os_cpu_count=os_cpu_count,
        cgroup_quota=cgroup_quota,
        affinity_count=affinity_count,
        env_override=None,
        source=source,
    )

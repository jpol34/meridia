from __future__ import annotations

import os
from pathlib import Path


def resolve_cache_dir() -> Path:
    """Same default as every CLI command's `--cache-dir` (`.cache/transitforge`), overridable via
    `TRANSITFORGE_CACHE_DIR` so the same Docker image works whether the mounted cache came from a
    Windows-host `evolve` run or a container-run one (see Dockerfile/docker-compose.yml)."""
    override = os.environ.get("TRANSITFORGE_CACHE_DIR")
    return Path(override) if override else Path(".cache/transitforge")


def resolve_db_path(cache_dir: Path | None = None) -> Path:
    """The live `evolve.db` written by `EvolutionStore`. When
    `TRANSITFORGE_DASHBOARD_SNAPSHOT_DB` is set (the Docker path -- see Phase 3a's spike result:
    direct WAL reads across a Docker Desktop bind mount are unreliable), read that path instead --
    a periodically-refreshed `sqlite3.backup()` snapshot, not the live WAL file."""
    snapshot_override = os.environ.get("TRANSITFORGE_DASHBOARD_SNAPSHOT_DB")
    if snapshot_override:
        return Path(snapshot_override)
    cache_dir = cache_dir or resolve_cache_dir()
    return cache_dir / "experiments" / "evolve.db"


def resolve_manifest_path(dataset_name: str = "smoke", cache_dir: Path | None = None) -> Path:
    cache_dir = cache_dir or resolve_cache_dir()
    return cache_dir / "datasets" / f"{dataset_name}.json"


def resolve_summary_path(output_dir: Path | None = None) -> Path:
    output_dir = output_dir or Path("output") / "evolve"
    return output_dir / "evolve_summary.json"

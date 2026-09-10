"""Diagnostic-only (NOT a gate) sweep: for every `ok` star in a dataset manifest, computes this
pipeline's REAL cadence-exclusion behavior (`quality_raw != 0`, stricter than lightkurve's
advertised "default" bitmask -- see `src/meridia/data/quality_gaps.py`'s module docstring) as
seed-independent quality-gap INTERVALS, and persists the results via `EvolutionStore`. Does NOT
compute transit-overlap -- that moved to `evolution/gap_recall_impact.py`/`meridia
gap-recall-impact`, which computes it fresh at join time from each scored row's own real seed.

Sibling to `scripts/prewarm_star_cache.py`, deliberately NOT a flag on it: prewarm is documented
as decoupled from `meridia.evolution` (nothing from that package is imported there on purpose --
see prewarm's own module docstring), while this script needs `EvolutionStore` for persistence.
Assumes prewarm has already run: this script never downloads, it only reads the local cache
manifest -- a cache miss for a star is skipped with a logged warning, not treated as a reason to
abort the whole sweep (see `quality_gaps.py::run_quality_gap_sweep`, the shared implementation
this script and the `meridia quality-gap-check` CLI command both call).

Usage: python scripts/quality_gap_check.py <dataset_manifest.json> <cache_dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.quality_gaps import format_quality_gap_sweep_summary, run_quality_gap_sweep
from meridia.evolution.store import EvolutionStore


def _parse_args(argv: list[str]) -> tuple[Path, Path]:
    manifest_path, cache_dir = Path(argv[0]), Path(argv[1])
    return manifest_path, cache_dir


def main() -> int:
    manifest_path, cache_dir = _parse_args(sys.argv[1:])

    manifest = DatasetManifest.load(manifest_path)
    entries = [e for e in manifest.entries if e.status == "ok"]

    def _log(msg: str) -> None:
        print(f"[quality-gap-check] {msg}", flush=True)

    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    try:
        checks = run_quality_gap_sweep(entries, cache_dir, store, log=_log)
    finally:
        store.close()

    print("\n" + format_quality_gap_sweep_summary(checks), flush=True)
    print(
        f"[quality-gap-check] done: {len(checks)}/{len(entries)} stars checked",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

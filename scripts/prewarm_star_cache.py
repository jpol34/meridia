"""Serially download every star referenced by a dataset manifest into the local cache, before
`evolve` starts its concurrent workers. Run once per cold container by run_evolve_job.sh --
see that script for why: funnel.py's per-star first-touch timeout (60s) is silently swallowed on
overrun, so a cold cache under 32-way concurrency can invisibly drop stars from candidate scoring
while the baseline (already cache-hit from the transported DB) uses the full set. Pre-warming
serially, off each entry's already-resolved `resolved_sector`, removes that risk entirely and
never re-resolves a different sector than the manifest recorded.

Usage: python scripts/prewarm_star_cache.py <dataset_manifest.json> <cache_dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

from transitforge.data.dataset_manifest import DatasetManifest
from transitforge.data.download import DownloadError, NoDataFoundError, download_light_curve


def main() -> int:
    manifest_path, cache_dir = Path(sys.argv[1]), Path(sys.argv[2])
    manifest = DatasetManifest.load(manifest_path)
    entries = [e for e in manifest.entries if e.status == "ok"]

    failures = []
    for i, entry in enumerate(entries, 1):
        try:
            download_light_curve(entry.tic_id, cache_dir, sector=entry.resolved_sector)
            print(f"[prewarm] {i}/{len(entries)} ok: TIC {entry.tic_id}", flush=True)
        except (DownloadError, NoDataFoundError) as exc:
            failures.append(entry.tic_id)
            print(f"[prewarm] {i}/{len(entries)} FAILED: TIC {entry.tic_id}: {exc}", flush=True)

    print(f"[prewarm] done: {len(entries) - len(failures)}/{len(entries)} cached", flush=True)
    if failures:
        print(f"[prewarm] failed stars: {failures}", flush=True)
    # Non-fatal: a star MAST genuinely can't serve today would also fail in a local run. The
    # point of this script is eliminating COLD-CACHE CONTENTION timeouts, not MAST outages.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

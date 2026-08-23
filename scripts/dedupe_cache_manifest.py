"""One-off cleanup for `.cache/<cache_dir>/manifest.json` accumulating duplicate download
entries for the same (tic_id, sector) -- live investigation of a stuck `evolve --resume` run
(see the `_PreparedStarCache.get_or_prepare` timeout fix in `evolution/funnel.py`) found the real
manifest had 69 of its 100 unique stars re-downloaded repeatedly (up to 18 times each) across many
past `evolve` crash/resume cycles. `CacheManifest.find` returns the FIRST matching entry, so a
correctly-cached star was never the problem for later lookups -- but the accumulated dead weight
(663 entries for 100 unique stars) makes the manifest slower to scan and load than necessary, and
the duplication itself is evidence worth clearing out rather than leaving to grow further.

Keeps exactly one entry per (tic_id, sector): the most recently downloaded entry whose
`local_path` still exists on disk. If NO entry in a group has a surviving file, the whole group is
dropped -- `_cache_hit` would have returned None for it anyway (matches existing behavior for that
star, not a regression), and a future `evolve` run will simply re-download it once, cleanly.

Usage:
    .venv/Scripts/python.exe scripts/dedupe_cache_manifest.py --cache-dir .cache/transitforge
    .venv/Scripts/python.exe scripts/dedupe_cache_manifest.py --cache-dir .cache/transitforge --dry-run

Writes a timestamped backup of the original manifest.json alongside it before overwriting, and is
safe to re-run (a second run against an already-deduped manifest is a no-op). Run from the same
working directory `evolve` itself is normally launched from (repo root) -- entries may store
relative paths, resolved against the current process's cwd, not `--cache-dir`.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from transitforge.data.cache import CacheManifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without writing the backup or the deduped manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = CacheManifest(args.cache_dir)

    with manifest._locked():
        entries = manifest._load()
        print(f"{len(entries)} total manifest entries before dedup")

        groups: dict[tuple[str, int], list] = {}
        for entry in entries:
            groups.setdefault((entry.tic_id, entry.sector), []).append(entry)
        print(f"{len(groups)} unique (tic_id, sector) pairs")

        kept = []
        n_dropped_stale_group = 0
        n_removed_duplicates = 0
        for (tic_id, sector), group in groups.items():
            if len(group) > 1:
                n_removed_duplicates += len(group) - 1
            survivors = [e for e in group if Path(e.local_path).exists()]
            if not survivors:
                n_dropped_stale_group += 1
                print(
                    f"  dropping {tic_id}/sector{sector}: no surviving file for any of {len(group)} entries"
                )
                continue
            newest = max(survivors, key=lambda e: e.downloaded_at)
            kept.append(newest)

        if n_removed_duplicates == 0 and n_dropped_stale_group == 0:
            print("Already deduped -- nothing to do")
            return

        if args.dry_run:
            print(
                f"[dry run] would remove {n_removed_duplicates} duplicate entr(y/ies), drop "
                f"{n_dropped_stale_group} fully-stale group(s), leaving {len(kept)} entries -- "
                "nothing written"
            )
            return

        backup_path = args.cache_dir / f"manifest.json.bak-{datetime.now():%Y%m%dT%H%M%S}"
        shutil.copy2(manifest.manifest_path, backup_path)
        print(f"Backed up original manifest to {backup_path}")

        manifest._entries = kept
        manifest.save()
        print(
            f"Removed {n_removed_duplicates} duplicate entr(y/ies), dropped {n_dropped_stale_group} "
            f"fully-stale group(s); {len(kept)} entries remain"
        )


if __name__ == "__main__":
    main()

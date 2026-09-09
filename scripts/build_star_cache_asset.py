"""Assemble the payload for a prebuilt MAST FITS cache release asset (P2-1): a pruned
`manifest.json` plus the list of cached FITS files a given dataset manifest actually needs.

Run by `scripts/build_star_cache_asset.sh`, which does the tarring and uploading. Split out so
the manifest surgery is Python (where `CacheManifest`/`DatasetManifest` already live) and the
transport is shell (where `gh` already lives).

What ends up in the asset, and why each piece is safe:

- `mastDownload/**` for exactly the `(tic_id, resolved_sector)` pairs in the dataset manifest.
  These are immutable MAST products with a recorded `source_hash` -- pure, run-independent INPUT.
  Nothing about an archive, a candidate, a run, or a baseline is in them.
- A `manifest.json` PRUNED to those same entries, so the asset carries no index rows pointing at
  files it does not ship.

`local_path` is stored ABSOLUTE in `CacheManifestEntry`, which is the whole reason this is built
inside a Railway container rather than from a dev box: paths recorded on Windows are meaningless
in the image. This script hard-fails if any kept entry's `local_path` does not sit under
`--cache-dir`, rather than quietly emitting an asset whose index points somewhere the consuming
container has never heard of.

Not included, deliberately: `experiments/` (the run DB). That is `STATE_ASSET`'s job, and
`STATE_ASSET` is a read-write self-clobbering slot -- mixing the two is exactly the failure this
repo's asset separation exists to prevent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from meridia.data.cache import CacheManifest
from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.splits import SplitName


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--out-manifest",
        type=Path,
        required=True,
        help="where to write the pruned manifest.json that goes into the asset",
    )
    parser.add_argument(
        "--out-filelist",
        type=Path,
        required=True,
        help="where to write the newline-separated CACHE_DIR-relative paths to tar",
    )
    parser.add_argument(
        "--splits",
        default="dev,validation",
        help="comma-separated splits to include. Defaults to dev,validation -- an evolve run "
        "structurally cannot reach HOLDOUT, so shipping it would inflate the asset with files "
        "no arm opens. Pass dev,validation,holdout to build a cache for the holdout campaign.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cache_dir = args.cache_dir.resolve()
    splits = tuple(SplitName(s.strip()) for s in args.splits.split(",") if s.strip())

    dataset = DatasetManifest.load(args.dataset_manifest)
    wanted: set[tuple[str, int]] = set()
    for entry in dataset.stars_in_split(*splits):
        sector = entry.resolved_sector if entry.resolved_sector is not None else entry.sector
        if sector is not None:
            wanted.add((entry.tic_id, int(sector)))

    cache = CacheManifest(cache_dir)
    kept = [e for e in cache._entries if (e.tic_id, e.sector) in wanted]

    seen: set[tuple[str, int]] = set()
    deduped = []
    for entry in kept:
        key = (entry.tic_id, entry.sector)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entry)

    missing = sorted(wanted - seen)
    if missing:
        raise SystemExit(
            f"ABORT: {len(missing)} of {len(wanted)} needed (tic_id, sector) pairs are not in "
            f"{cache_dir / 'manifest.json'} (e.g. {missing[:5]}). Build this asset from a "
            "container whose cache is already fully prewarmed -- a partial asset is worse than "
            "none, because it looks complete."
        )

    rel_paths = []
    for entry in deduped:
        local = Path(entry.local_path)
        try:
            rel = local.resolve().relative_to(cache_dir)
        except ValueError as exc:
            raise SystemExit(
                f"ABORT: manifest entry for TIC {entry.tic_id} sector {entry.sector} has "
                f"local_path={entry.local_path!r}, which is not under --cache-dir "
                f"({cache_dir}). local_path is stored absolute, so this asset must be built in "
                "the same container layout it will be consumed in."
            ) from exc
        if not local.exists():
            raise SystemExit(
                f"ABORT: manifest lists {entry.local_path} for TIC {entry.tic_id} but the file "
                "does not exist. Refusing to build an asset whose index over-promises."
            )
        rel_paths.append(rel.as_posix())

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(
        json.dumps([json.loads(e.model_dump_json()) for e in deduped], indent=2)
    )
    args.out_filelist.parent.mkdir(parents=True, exist_ok=True)
    args.out_filelist.write_text("\n".join(rel_paths) + "\n")

    total_bytes = sum((cache_dir / p).stat().st_size for p in rel_paths)
    print(f"STAR_CACHE_ENTRIES {len(deduped)}")
    print(f"STAR_CACHE_FILES {len(rel_paths)}")
    print(f"STAR_CACHE_BYTES {total_bytes}")


if __name__ == "__main__":
    main()

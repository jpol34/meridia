from __future__ import annotations

import time as time_module
from datetime import datetime, timezone
from pathlib import Path

from transitforge.data.dataset_config import DatasetConfig
from transitforge.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from transitforge.data.download import DownloadError, NoDataFoundError, download_light_curve
from transitforge.data.splits import SplitRatios, assign_split

_RETRY_BACKOFF_SECONDS = 2.0


def prepare_dataset(
    config: DatasetConfig,
    cache_dir: Path,
    seed: int,
    ratios: SplitRatios = SplitRatios(),
    config_path: str = "",
) -> DatasetManifest:
    """Download/cache every star in `config` (reusing `download_light_curve`'s existing
    per-file cache) and assign deterministic dev/validation/holdout splits by TIC ID.

    Per-star failures are caught and recorded rather than aborting the whole run: MAST
    availability is known-flaky, and `download_light_curve` already caches successes, so
    re-running after fixing one bad TIC ID is cheap and idempotent. Each star gets one retry
    after a short backoff before being recorded as failed.
    """
    entries: list[DatasetStarEntry] = []

    for star in config.stars:
        lc = cache_entry = None
        last_error: Exception | None = None

        for attempt in range(2):
            try:
                lc, cache_entry = download_light_curve(star.tic_id, cache_dir, sector=star.sector)
                last_error = None
                break
            except (NoDataFoundError, DownloadError) as exc:
                last_error = exc
            except Exception as exc:  # defensive: lightkurve/astroquery can raise other types
                last_error = exc

            if attempt == 0:
                time_module.sleep(_RETRY_BACKOFF_SECONDS)

        if last_error is not None or cache_entry is None:
            entries.append(
                DatasetStarEntry(
                    tic_id=star.tic_id,
                    sector=star.sector,
                    split=None,
                    status="failed",
                    error=str(last_error),
                )
            )
            continue

        split = assign_split(star.tic_id, seed, ratios)
        entries.append(
            DatasetStarEntry(
                tic_id=star.tic_id,
                sector=star.sector,
                resolved_sector=cache_entry.sector,
                split=split,
                status="ok",
                cache_local_path=cache_entry.local_path,
            )
        )

    return DatasetManifest(
        dataset_name=config.name,
        config_path=config_path,
        seed=seed,
        split_ratios=ratios,
        created_at=datetime.now(timezone.utc),
        entries=entries,
    )

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import lightkurve as lk

from meridia.data.cache import CacheManifest, CacheManifestEntry


class NoDataFoundError(RuntimeError):
    pass


class DownloadError(RuntimeError):
    pass


def download_light_curve(
    tic_id: str,
    cache_dir: Path,
    sector: int | None = None,
):
    """Search MAST for a SPOC light curve for `tic_id` and download it,
    recording it in the local cache manifest. Reuses an already-cached file
    if the manifest already has an entry for (tic_id, sector).

    When `sector` is already resolved (the caller knows exactly which sector it wants -- e.g.
    `DatasetStarEntry.resolved_sector` from a prior `prepare-data` run), a cache hit is returned
    WITHOUT any MAST network call: the whole point of caching the resolved sector is to never
    need to ask MAST "which sector is this?" again for a star we've already resolved. The MAST
    search only runs when `sector` is None (still unresolved) or the cache misses.

    Raises NoDataFoundError / DownloadError with a clear message on failure
    instead of propagating a raw network traceback.
    """
    cache_dir = Path(cache_dir)
    # Deliberately a FRESH CacheManifest every call, not one constructed once and reused/cached
    # by the caller: this is what guarantees every download sees the latest manifest state
    # committed by ANY process sharing cache_dir (another worker thread, or a wholly separate
    # process/container) before deciding whether to skip a MAST search. Construction cost is one
    # lock acquisition + a small JSON parse (see cache.py's `_locked`/`_load`) -- not a
    # scalability concern at this pipeline's star-count/concurrency scale, and reusing an
    # instance across calls would go stale the moment any other writer touches manifest.json.
    manifest = CacheManifest(cache_dir)

    if sector is not None:
        hit = _cache_hit(manifest, tic_id, sector)
        if hit is not None:
            return hit

    try:
        search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC", sector=sector)
    except Exception as exc:  # network/MAST errors of many possible types
        raise DownloadError(f"MAST search failed for TIC {tic_id}: {exc}") from exc

    if len(search) == 0:
        raise NoDataFoundError(
            f"No SPOC light curve found on MAST for TIC {tic_id} (sector={sector})"
        )

    chosen = search[0]
    resolved_sector = int(chosen.table["sequence_number"][0])

    hit = _cache_hit(manifest, tic_id, resolved_sector)
    if hit is not None:
        return hit

    try:
        lc = chosen.download(download_dir=str(cache_dir))
    except Exception as exc:
        raise DownloadError(
            f"MAST download failed for TIC {tic_id} sector {resolved_sector}: {exc}"
        ) from exc

    local_path = lc.meta.get("FILENAME") or str(cache_dir)
    source_hash = _hash_file(local_path) if Path(local_path).exists() else ""

    entry = CacheManifestEntry(
        tic_id=tic_id,
        sector=resolved_sector,
        cadence=str(lc.meta.get("TIMEDEL", "unknown")),
        pipeline="SPOC",
        file_id=str(lc.meta.get("OBJECT", tic_id)),
        downloaded_at=datetime.now(UTC),
        preprocessing_version=None,
        local_path=str(local_path),
        source_hash=source_hash,
    )
    manifest.add(entry)

    return lc, entry


def _cache_hit(manifest: CacheManifest, tic_id: str, sector: int):
    """Shared cache-hit lookup: a manifest entry for (tic_id, sector) whose file still exists
    on disk. Used both for the pre-search fast path (sector already resolved) and the
    post-search path (sector just resolved by the MAST search), so a future change to cache-hit
    validation only needs to happen once."""
    cached = manifest.find(tic_id, sector)
    if cached is not None and Path(cached.local_path).exists():
        return lk.read(cached.local_path), cached
    return None


def _hash_file(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

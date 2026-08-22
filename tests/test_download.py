from __future__ import annotations

from datetime import UTC, datetime

import pytest

from transitforge.data import download as download_module
from transitforge.data.cache import CacheManifest, CacheManifestEntry
from transitforge.data.download import download_light_curve


def test_cached_resolved_sector_skips_mast_search(tmp_path, monkeypatch):
    """A resolved (tic_id, sector) already on disk must short-circuit before any network call --
    lk.search_lightcurve should never be invoked on a cache hit."""
    local_path = tmp_path / "fake_lc.fits"
    local_path.write_text("not a real fits file, just needs to exist")

    manifest = CacheManifest(tmp_path)
    manifest.add(
        CacheManifestEntry(
            tic_id="123",
            sector=5,
            cadence="0.001",
            pipeline="SPOC",
            file_id="TIC 123",
            downloaded_at=datetime.now(UTC),
            preprocessing_version=None,
            local_path=str(local_path),
            source_hash="deadbeef",
        )
    )

    def _boom(*args, **kwargs):
        raise AssertionError("lk.search_lightcurve should not be called on a cache hit")

    monkeypatch.setattr(download_module.lk, "search_lightcurve", _boom)
    monkeypatch.setattr(download_module.lk, "read", lambda path: ("SENTINEL_LC", path))

    lc, cached = download_light_curve("123", tmp_path, sector=5)

    assert lc == ("SENTINEL_LC", str(local_path))
    assert cached.local_path == str(local_path)


def test_missing_cache_entry_falls_back_to_search(tmp_path, monkeypatch):
    """No matching cache entry -- and no crash from the fast path -- means the normal
    MAST-search path still runs (verified by the existing search-then-download behavior)."""
    called = {}

    def _fake_search(*args, **kwargs):
        called["hit"] = True
        raise RuntimeError("network unavailable in test")

    monkeypatch.setattr(download_module.lk, "search_lightcurve", _fake_search)

    with pytest.raises(download_module.DownloadError):
        download_light_curve("999", tmp_path, sector=7)

    assert called.get("hit") is True

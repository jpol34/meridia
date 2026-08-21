from __future__ import annotations

from datetime import datetime, timezone

import pytest

from transitforge.data import prepare as prepare_module
from transitforge.data.cache import CacheManifestEntry
from transitforge.data.dataset_config import DatasetConfig, StarConfig
from transitforge.data.download import NoDataFoundError
from transitforge.data.splits import SplitRatios


def _fake_cache_entry(tic_id: str, sector: int) -> CacheManifestEntry:
    return CacheManifestEntry(
        tic_id=tic_id,
        sector=sector,
        cadence="120",
        pipeline="SPOC",
        file_id=tic_id,
        downloaded_at=datetime.now(timezone.utc),
        local_path=f"/tmp/{tic_id}.fits",
        source_hash="",
    )


def test_prepare_dataset_isolates_per_star_failures(monkeypatch, tmp_path):
    def fake_download(tic_id, cache_dir, sector=None):
        if tic_id == "bad":
            raise NoDataFoundError("no data found for bad")
        return object(), _fake_cache_entry(tic_id, sector or 1)

    monkeypatch.setattr(prepare_module, "download_light_curve", fake_download)
    monkeypatch.setattr(prepare_module.time_module, "sleep", lambda _seconds: None)

    config = DatasetConfig(
        name="test",
        stars=[
            StarConfig(tic_id="good1", sector=1),
            StarConfig(tic_id="bad", sector=None),
            StarConfig(tic_id="good2", sector=2),
        ],
    )

    manifest = prepare_module.prepare_dataset(config, tmp_path, seed=42, ratios=SplitRatios())

    statuses = {e.tic_id: e.status for e in manifest.entries}
    assert statuses == {"good1": "ok", "bad": "failed", "good2": "ok"}

    bad_entry = next(e for e in manifest.entries if e.tic_id == "bad")
    assert bad_entry.split is None
    assert bad_entry.error is not None

    good_entries = [e for e in manifest.entries if e.status == "ok"]
    assert all(e.split is not None for e in good_entries)


def test_prepare_dataset_writes_manifest(monkeypatch, tmp_path):
    def fake_download(tic_id, cache_dir, sector=None):
        return object(), _fake_cache_entry(tic_id, sector or 1)

    monkeypatch.setattr(prepare_module, "download_light_curve", fake_download)

    config = DatasetConfig(name="test", stars=[StarConfig(tic_id="1", sector=1)])
    manifest = prepare_module.prepare_dataset(config, tmp_path, seed=1, ratios=SplitRatios())

    out_path = tmp_path / "manifest.json"
    manifest.save(out_path)

    assert out_path.exists()

from __future__ import annotations

from datetime import UTC, datetime

from transitforge.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from transitforge.data.splits import SplitName, SplitRatios


def _sample_manifest() -> DatasetManifest:
    return DatasetManifest(
        dataset_name="smoke",
        config_path="configs/smoke_dataset.yaml",
        seed=42,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=[
            DatasetStarEntry(
                tic_id="1",
                sector=1,
                resolved_sector=1,
                split=SplitName.DEV,
                status="ok",
                cache_local_path="/tmp/1.fits",
            ),
            DatasetStarEntry(
                tic_id="2",
                sector=None,
                resolved_sector=2,
                split=SplitName.VALIDATION,
                status="ok",
                cache_local_path="/tmp/2.fits",
            ),
            DatasetStarEntry(
                tic_id="3",
                sector=None,
                split=None,
                status="failed",
                error="no data found",
            ),
        ],
    )


def test_dataset_manifest_save_load_round_trip(tmp_path):
    manifest = _sample_manifest()
    path = tmp_path / "smoke.json"

    manifest.save(path)
    loaded = DatasetManifest.load(path)

    assert loaded.dataset_name == manifest.dataset_name
    assert loaded.seed == manifest.seed
    assert len(loaded.entries) == 3
    assert loaded.entries[0].split == SplitName.DEV


def test_stars_in_split_filters_and_excludes_failed():
    manifest = _sample_manifest()

    dev_only = manifest.stars_in_split(SplitName.DEV)
    assert [e.tic_id for e in dev_only] == ["1"]

    dev_and_val = manifest.stars_in_split(SplitName.DEV, SplitName.VALIDATION)
    assert {e.tic_id for e in dev_and_val} == {"1", "2"}

    holdout_only = manifest.stars_in_split(SplitName.HOLDOUT)
    assert holdout_only == []

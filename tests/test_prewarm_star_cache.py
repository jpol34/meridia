from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import prewarm_star_cache  # noqa: E402

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry  # noqa: E402
from meridia.data.splits import SplitName, SplitRatios  # noqa: E402


def _manifest_path(tmp_path):
    entries = [
        DatasetStarEntry(
            tic_id="d0", sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
        ),
        DatasetStarEntry(
            tic_id="v0", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        ),
        DatasetStarEntry(
            tic_id="h0", sector=1, resolved_sector=1, split=SplitName.HOLDOUT, status="ok"
        ),
    ]
    manifest = DatasetManifest(
        dataset_name="test",
        config_path="c.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )
    path = tmp_path / "manifest.json"
    manifest.save(path)
    return path


def test_prewarm_defaults_to_all_splits(tmp_path, monkeypatch):
    downloaded = []
    monkeypatch.setattr(
        prewarm_star_cache,
        "download_light_curve",
        lambda tic_id, cache_dir, sector=None: downloaded.append(tic_id),
    )
    monkeypatch.setattr(
        sys, "argv", ["prewarm_star_cache.py", str(_manifest_path(tmp_path)), str(tmp_path)]
    )
    assert prewarm_star_cache.main() == 0
    assert sorted(downloaded) == ["d0", "h0", "v0"]


def test_prewarm_splits_filters_to_requested_splits(tmp_path, monkeypatch):
    downloaded = []
    monkeypatch.setattr(
        prewarm_star_cache,
        "download_light_curve",
        lambda tic_id, cache_dir, sector=None: downloaded.append(tic_id),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prewarm_star_cache.py",
            str(_manifest_path(tmp_path)),
            str(tmp_path),
            "--splits",
            "dev,validation",
        ],
    )
    assert prewarm_star_cache.main() == 0
    assert sorted(downloaded) == ["d0", "v0"]

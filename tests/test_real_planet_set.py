from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.real_planet_set import (
    Cadence,
    RealPlanetSet,
    RealPlanetStar,
    assert_disjoint_from_injection_universe,
    assert_disjoint_from_manifest,
    load_real_planet_set,
)
from meridia.data.splits import SplitName, SplitRatios
from meridia.evolution.loop import _hash_manifest


def _star(tic_id: str, cadence: Cadence = Cadence.TWO_MINUTE) -> RealPlanetStar:
    return RealPlanetStar(
        tic_id=tic_id,
        toi_id=f"TOI-{tic_id}",
        period_days=3.14,
        epoch_btjd=1500.5,
        duration_hours=2.1,
        depth_ppm=850.0,
        n_observed_events=4,
        cadence=cadence,
    )


def _valid_set(name: str = "test-real-planets") -> RealPlanetSet:
    return RealPlanetSet(
        name=name,
        description="synthetic fixture set for tests",
        open=[_star("1001"), _star("1002")],
        sealed=[_star("2001"), _star("2002"), _star("2003")],
    )


def _manifest(entries: list[DatasetStarEntry]) -> DatasetManifest:
    return DatasetManifest(
        dataset_name="fixture",
        config_path="configs/fixture.yaml",
        seed=42,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )


def _ok_entry(tic_id: str, split: SplitName) -> DatasetStarEntry:
    return DatasetStarEntry(
        tic_id=tic_id,
        sector=1,
        resolved_sector=1,
        split=split,
        status="ok",
        cache_local_path=f"/tmp/{tic_id}.fits",
    )


def test_valid_set_loads_cleanly(tmp_path):
    real_set = _valid_set()
    path = tmp_path / "real_planets.json"
    real_set.save(path)

    manifest = _manifest([_ok_entry("501", SplitName.DEV), _ok_entry("502", SplitName.VALIDATION)])

    loaded = load_real_planet_set(path, manifest, injection_universe_tic_ids=["601", "602"])
    assert {s.tic_id for s in loaded.open} == {"1001", "1002"}
    assert loaded.all_tic_ids() == {"1001", "1002", "2001", "2002", "2003"}


def test_open_sealed_overlap_raises():
    with pytest.raises(ValueError, match="open.*sealed"):
        RealPlanetSet(
            name="overlap",
            open=[_star("9001")],
            sealed=[_star("9001")],  # deliberately shared TIC ID
        )


def test_manifest_overlap_raises(tmp_path):
    real_set = _valid_set()
    path = tmp_path / "real_planets.json"
    real_set.save(path)

    # Deliberately reuses a real-planet-set TIC ID ("2001", a sealed star) as a manifest entry.
    manifest = _manifest([_ok_entry("2001", SplitName.DEV)])

    with pytest.raises(ValueError, match="manifest"):
        load_real_planet_set(path, manifest)


def test_injection_universe_overlap_raises(tmp_path):
    real_set = _valid_set()
    path = tmp_path / "real_planets.json"
    real_set.save(path)

    manifest = _manifest([_ok_entry("501", SplitName.DEV)])

    # Deliberately reuses a real-planet-set TIC ID ("1002", an open star) in the injection universe.
    with pytest.raises(ValueError, match="injection"):
        load_real_planet_set(path, manifest, injection_universe_tic_ids=["777", "1002"])


def test_assert_disjoint_helpers_directly():
    real_set = _valid_set()

    manifest_clean = _manifest([_ok_entry("501", SplitName.DEV)])
    assert_disjoint_from_manifest(real_set, manifest_clean)  # no raise

    manifest_dirty = _manifest([_ok_entry("1001", SplitName.DEV)])
    with pytest.raises(ValueError):
        assert_disjoint_from_manifest(real_set, manifest_dirty)

    assert_disjoint_from_injection_universe(real_set, ["888", "999"])  # no raise
    with pytest.raises(ValueError):
        assert_disjoint_from_injection_universe(real_set, ["888", "2003"])


def test_sealed_gated_behind_allow_sealed():
    real_set = _valid_set()

    assert {s.tic_id for s in real_set.open_stars()} == {"1001", "1002"}

    with pytest.raises(PermissionError):
        real_set.sealed_stars()

    with pytest.raises(PermissionError):
        real_set.sealed_stars(allow_sealed=False)

    sealed = real_set.sealed_stars(allow_sealed=True)
    assert {s.tic_id for s in sealed} == {"2001", "2002", "2003"}

    with pytest.raises(PermissionError):
        real_set.all_stars()

    all_stars = real_set.all_stars(allow_sealed=True)
    assert len(all_stars) == 5


def test_cadence_round_trips_through_serialization(tmp_path):
    real_set = RealPlanetSet(
        name="cadence-fixture",
        open=[_star("3001", cadence=Cadence.FAST_20S)],
        sealed=[_star("3002", cadence=Cadence.TWO_MINUTE)],
    )
    path = tmp_path / "cadence.json"
    real_set.save(path)

    raw = json.loads(path.read_text())
    assert raw["open"][0]["cadence"] == "20s"
    assert raw["sealed"][0]["cadence"] == "2min"

    loaded = RealPlanetSet.load_raw(path)
    assert loaded.open[0].cadence == Cadence.FAST_20S
    assert loaded.sealed[0].cadence == Cadence.TWO_MINUTE


def test_constructing_real_planet_set_does_not_change_hash_manifest():
    """Provably decoupled, not decoupled by omission: constructing (and even loading/saving) a
    RealPlanetSet must not alter `_hash_manifest`'s output for a fixed DatasetManifest, since
    that hash is the archive scope key every archive row/baseline cache/champion-resume lookup
    keys off of."""
    manifest = _manifest([_ok_entry("501", SplitName.DEV), _ok_entry("502", SplitName.VALIDATION)])
    hash_before = _hash_manifest(manifest)

    real_set = _valid_set()
    assert_disjoint_from_manifest(real_set, manifest)
    assert_disjoint_from_injection_universe(real_set, ["601"])

    hash_after = _hash_manifest(manifest)
    assert hash_before == hash_after

    # DatasetManifest's own schema (the fields _hash_manifest serializes) must not have gained
    # anything real-planet-set-related.
    manifest_fields = set(DatasetManifest.model_fields) | set(DatasetStarEntry.model_fields)
    assert not any("real_planet" in f or "sealed" in f or "toi" in f for f in manifest_fields)

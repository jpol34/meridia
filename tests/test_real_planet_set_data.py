"""Sanity checks on the actual curated Phase 5.1-A data file (`datasets/real_planets.json`), as
opposed to `test_real_planet_set.py`, which only exercises the `RealPlanetSet` type/loader against
synthetic fixtures. See `datasets/README.md` for the real data source, query, and exclusions this
file's assertions are meant to hold accountable."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import yaml

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.real_planet_set import Cadence, RealPlanetSet, assert_disjoint_from_manifest
from meridia.data.splits import SplitRatios, assign_split

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_PLANETS_PATH = REPO_ROOT / "datasets" / "real_planets.json"
SMOKE_DATASET_CONFIG_PATH = REPO_ROOT / "configs" / "smoke_dataset.yaml"


def _load() -> RealPlanetSet:
    return RealPlanetSet.load_raw(REAL_PLANETS_PATH)


def test_file_exists_and_loads():
    assert REAL_PLANETS_PATH.exists(), f"missing {REAL_PLANETS_PATH}"
    real_set = _load()
    assert isinstance(real_set, RealPlanetSet)


def test_at_least_fifty_stars_total():
    real_set = _load()
    all_ids = real_set.all_tic_ids()
    assert len(all_ids) >= 50, f"expected >=50 real-planet stars, got {len(all_ids)}"


def test_open_and_sealed_both_populated_and_disjoint():
    real_set = _load()
    assert len(real_set.open) >= 5, "open subset should be a real, non-trivial dev-iteration set"
    assert len(real_set.sealed) >= 30, "sealed subset should be the majority"
    open_ids = {s.tic_id for s in real_set.open}
    sealed_ids = {s.tic_id for s in real_set.sealed}
    assert open_ids.isdisjoint(sealed_ids)


def test_no_duplicate_tic_ids():
    real_set = _load()
    all_stars = real_set.all_stars(allow_sealed=True)
    tic_ids = [s.tic_id for s in all_stars]
    assert len(tic_ids) == len(set(tic_ids)), "duplicate tic_id found in real_planets.json"


def test_both_cadences_represented():
    """The smoke set showed ~8% fast-cadence; nothing guarantees a given real subsample hits both,
    but this assembly's own README records 29 fast / 71 normal, so require both are present as a
    regression guard against a future accidental re-generation collapsing to one cadence."""
    real_set = _load()
    all_stars = real_set.all_stars(allow_sealed=True)
    cadences = {s.cadence for s in all_stars}
    assert Cadence.TWO_MINUTE in cadences
    assert Cadence.FAST_20S in cadences


def test_periods_in_plausible_real_range():
    real_set = _load()
    all_stars = real_set.all_stars(allow_sealed=True)
    for s in all_stars:
        assert 0.1 <= s.period_days <= 30.0, (
            f"implausible period for TIC {s.tic_id}: {s.period_days}"
        )


def test_fields_are_real_looking_not_placeholder():
    """Basic non-degeneracy checks: no zero/negative physical quantities, no obviously-fabricated
    round numbers across the board, epoch in a plausible TESS-era BTJD range."""
    real_set = _load()
    all_stars = real_set.all_stars(allow_sealed=True)
    for s in all_stars:
        assert s.duration_hours > 0
        assert s.depth_ppm > 0
        assert s.n_observed_events >= 1
        # BTJD = BJD - 2457000; TESS science operations began ~2018 (BTJD ~ 1325). The catalog's
        # `pl_tranmid` is the nearest-fit transit epoch to the ephemeris, which for a short-period
        # TOI can legitimately fall after this file's 2026-09 assembly date (BTJD ~3540) -- e.g. a
        # transit ephemeris propagated to the next predicted event. Bound loosely rather than tie
        # this to "now", so as not to flag real, correctly-propagated epochs as bad data.
        assert 1300.0 <= s.epoch_btjd <= 5500.0, (
            f"implausible epoch for TIC {s.tic_id}: {s.epoch_btjd}"
        )
    # not every star can plausibly share the exact same depth/duration/period -- guard against a
    # degenerate "same placeholder repeated" bug.
    assert len({s.period_days for s in all_stars}) > 1
    assert len({s.depth_ppm for s in all_stars}) > 1


def test_disjoint_from_smoke_dataset_manifest():
    """Reproduces the real disjointness check this dataset was assembled under: real_planets.json
    must not overlap configs/smoke_dataset.yaml's DEV/VALIDATION/HOLDOUT stars."""
    with open(SMOKE_DATASET_CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    seed = 42
    entries = [
        DatasetStarEntry(
            tic_id=str(star["tic_id"]),
            sector=star.get("sector"),
            resolved_sector=star.get("sector"),
            split=assign_split(str(star["tic_id"]), seed=seed),
            status="ok",
            cache_local_path=None,
        )
        for star in cfg["stars"]
    ]
    manifest = DatasetManifest(
        dataset_name="smoke",
        config_path="configs/smoke_dataset.yaml",
        seed=seed,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )

    real_set = _load()
    assert_disjoint_from_manifest(real_set, manifest)  # raises ValueError on overlap

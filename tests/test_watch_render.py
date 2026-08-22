from __future__ import annotations

from datetime import datetime

import pytest
from rich.console import Console

from transitforge.cli import watch
from transitforge.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from transitforge.data.splits import SplitName, SplitRatios
from transitforge.evolution.store import EvolutionStore


def _manifest(tmp_path, n_dev=4, n_validation=2):
    entries = [
        DatasetStarEntry(
            tic_id=f"dev{i}", sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
        )
        for i in range(n_dev)
    ] + [
        DatasetStarEntry(
            tic_id=f"val{i}", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        )
        for i in range(n_validation)
    ]
    manifest = DatasetManifest(
        dataset_name="watchtest",
        config_path="configs/smoke_dataset.yaml",
        seed=42,
        split_ratios=SplitRatios(),
        created_at=datetime(2026, 1, 1),
        entries=entries,
    )
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    manifest.save(datasets_dir / "watchtest.json")
    return manifest


def _funnel_config_path(tmp_path):
    path = tmp_path / "funnel.yaml"
    path.write_text("stage1_n_dev_stars: 3\nstage3_injection_seeds: 2\nstage3_control_seeds: 8\n")
    return path


@pytest.fixture
def seeded_db(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "watchtest", 42)
    store.insert_generation("run1", 0, None, 0.0, 0.5, False, 0, [])

    pending_id = store.insert_candidate(
        1, None, "an in-flight candidate", "print('running')", "pending", run_id="run1"
    )
    for i in range(2):
        store.insert_evaluation_event(
            "run1", 1, pending_id, f"dev{i}", "weak", 42, "stage2", "not_recovered", 0.1, 1.0
        )
    store.close()
    return db_path, tmp_path


def test_render_shows_in_flight_candidate_with_exact_totals(seeded_db):
    db_path, cache_dir = seeded_db
    _manifest(cache_dir)
    funnel_config_path = _funnel_config_path(cache_dir)

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {}
    group = watch.render(db_path, "run1", cache_dir, funnel_config_path, progress, slot_state, 4)

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()

    assert "run1"[:12] in text
    assert "stage2" in text
    # 4 dev stars x 3 pre-stage3 cases = 12 total for stage2; 2 events already recorded.
    assert "2/12" in text


def test_render_degrades_to_indeterminate_bar_without_manifest(seeded_db):
    db_path, cache_dir = seeded_db
    funnel_config_path = _funnel_config_path(cache_dir)  # no manifest saved for this dataset

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {}
    # Must not raise even though the dataset manifest doesn't exist.
    group = watch.render(db_path, "run1", cache_dir, funnel_config_path, progress, slot_state, 4)

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()
    assert "stage2" in text


def test_render_handles_no_runs_yet(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.close()

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {}
    group = watch.render(
        db_path, None, tmp_path, tmp_path / "nonexistent.yaml", progress, slot_state, 4
    )

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()
    assert "No `evolve` runs recorded yet" in text


def test_overflow_line_when_more_in_flight_than_slots(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "watchtest", 42)
    for i in range(3):
        store.insert_candidate(1, None, f"candidate {i}", "print('x')", "pending", run_id="run1")
    store.close()

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {}
    group = watch.render(
        db_path, "run1", tmp_path, tmp_path / "nonexistent.yaml", progress, slot_state, 2
    )

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()
    assert "+1 more running" in text

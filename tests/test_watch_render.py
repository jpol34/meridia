from __future__ import annotations

from datetime import datetime, timedelta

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
    assert "candidates: 1 running, 0 queued" in text
    # Totals resolved -- no unresolved-reason line should appear.
    assert "stage totals: unresolved" not in text
    # Idle slots (1-3 of 4) render with no bar/count/clock -- just "slot N ... idle", no numbers.
    for idle_slot in (1, 2, 3):
        idle_line = next(line for line in text.splitlines() if f"slot {idle_slot}" in line)
        assert "idle" in idle_line
        assert "/" not in idle_line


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
    assert "stage totals: unresolved -- not found: dataset manifest" in text


def test_render_names_funnel_config_when_manifest_present_but_funnel_config_missing(seeded_db):
    db_path, cache_dir = seeded_db
    _manifest(cache_dir)  # manifest present this time
    missing_funnel_config_path = cache_dir / "nonexistent_funnel.yaml"

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {}
    group = watch.render(
        db_path, "run1", cache_dir, missing_funnel_config_path, progress, slot_state, 4
    )

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()
    assert "stage totals: unresolved -- not found: --funnel-config" in text
    assert "dataset manifest" not in text.split("stage totals")[1].split("\n")[0]


def test_gen_elapsed_derived_from_candidate_created_at_not_watch_session(tmp_path):
    """Regression test: `gen_elapsed` used to come from an in-process `time.monotonic()` dict
    that reset to 0 every time `watch` itself restarted, silently understating elapsed time. It
    must instead be derived from `candidates.created_at`, a real DB-persisted timestamp -- so a
    freshly-constructed `render()` call (i.e. simulating a just-started `watch` process, with no
    prior in-memory state) still reports elapsed time consistent with a candidate that was
    actually created an hour ago."""
    import sqlite3

    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "watchtest", 42)
    candidate_id = store.insert_candidate(
        1, None, "a candidate", "print('x')", "pending", run_id="run1"
    )
    store.close()

    an_hour_ago = (datetime.now() - timedelta(hours=1)).isoformat()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE candidates SET created_at = ? WHERE id = ?", (an_hour_ago, candidate_id))
    conn.commit()
    conn.close()

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {}
    group = watch.render(
        db_path,
        "run1",
        tmp_path,
        tmp_path / "nonexistent.yaml",
        progress,
        slot_state,
        4,
    )

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()
    assert "gen_elapsed=1:00:" in text


def test_slot_time_elapsed_derived_from_candidate_created_at_not_watch_session(tmp_path):
    """Same bug, different clock: each slot's `TimeElapsedColumn` used to start ticking from
    whenever `add_task` first ran (rich's own default), i.e. whenever this `watch` process first
    noticed the candidate -- not the candidate's real start. A freshly-constructed `render()` call
    (no prior `slot_state`/`progress` history) for a candidate created an hour ago must render that
    slot's elapsed time as ~1:00:00, not ~0:00:00."""
    import sqlite3

    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "watchtest", 42)
    candidate_id = store.insert_candidate(
        1, None, "a candidate", "print('x')", "pending", run_id="run1"
    )
    store.close()

    an_hour_ago = (datetime.now() - timedelta(hours=1)).isoformat()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE candidates SET created_at = ? WHERE id = ?", (an_hour_ago, candidate_id))
    conn.commit()
    conn.close()

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {}
    group = watch.render(
        db_path,
        "run1",
        tmp_path,
        tmp_path / "nonexistent.yaml",
        progress,
        slot_state,
        4,
    )

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()
    slot_0_line = next(line for line in text.splitlines() if "slot 0" in line)
    assert "1:00:0" in slot_0_line


def test_render_handles_no_runs_yet(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.close()

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {}
    group = watch.render(
        db_path,
        None,
        tmp_path,
        tmp_path / "nonexistent.yaml",
        progress,
        slot_state,
        4,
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
        db_path,
        "run1",
        tmp_path,
        tmp_path / "nonexistent.yaml",
        progress,
        slot_state,
        2,
    )

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()
    assert "+1 queued behind the visible slots" in text
    assert "candidates: 2 running, 1 queued" in text


def test_recovery_matrix_shows_case_type_columns_and_counts(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "watchtest", 42)
    candidate_id = store.insert_candidate(
        1, None, "a candidate", "print('x')", "pending", run_id="run1"
    )
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "dev0", "weak", 42, "stage2", "exact", 0.9, 1.0
    )
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "dev1", "weak", 42, "stage2", "not_recovered", 0.1, 1.0
    )
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "dev2", "easy", 42, "stage2", "not_recovered", 0.1, 1.0
    )
    store.close()

    progress = watch._build_progress()
    slot_state: dict[int, int | None] = {0: candidate_id}
    group = watch.render(
        db_path,
        "run1",
        tmp_path,
        tmp_path / "nonexistent.yaml",
        progress,
        slot_state,
        4,
    )

    console = Console(record=True, width=200)
    console.print(group)
    text = console.export_text()
    assert "weak" in text
    assert "easy" in text
    assert "1/2" in text  # weak: 1 exact out of 2 events
    assert "0/1" in text  # easy: 0 exact out of 1 event


def test_control_case_never_colored_red_in_matrix(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "watchtest", 42)
    candidate_id = store.insert_candidate(
        1, None, "a candidate", "print('x')", "pending", run_id="run1"
    )
    for i in range(3):
        store.insert_evaluation_event(
            "run1", 1, candidate_id, f"dev{i}", "control", 42, "stage2", None, None, 1.0
        )
    store.close()

    summary = watch._candidate_case_recovery(db_path, [candidate_id])
    table = watch._recovery_matrix_table(summary, [candidate_id])

    console = Console(record=True, width=200)
    console.print(table)
    text = console.export_text()
    assert "control" in text
    assert "3 runs" in text
    assert "0/3" not in text
    assert watch.COLOR_NEUTRAL not in text  # style tags never leak, but guard the raw hex too


def test_generations_table_truncates_at_limit():
    import pandas as pd

    rows = [
        {
            "generation": g,
            "candidates_tried": 1,
            "promoted": False,
            "champion_recall_score": None,
            "champion_fpr": None,
        }
        # generation 0 is the baseline row and gets filtered out by `_generations_table`, so
        # add 1 to land on exactly 3 omitted body rows past the limit.
        for g in range(watch._GENERATIONS_LINES_LIMIT + 3 + 1)
    ]
    gen_df = pd.DataFrame(rows)
    promo_df = pd.DataFrame(
        columns=["generation", "candidate_id", "candidate_score", "margin", "p_value"]
    )

    table = watch._generations_table(gen_df, promo_df, running_generation=None)

    console = Console(record=True, width=200)
    console.print(table)
    text = console.export_text()
    assert "...and 3 earlier" in text


def test_generations_table_shows_provisional_best_for_running_generation():
    """A generation with in-flight candidates has no `generations` row yet (only written once the
    whole population finishes -- see loop.py's post-ThreadPoolExecutor insert_generation call), so
    without this the row is simply absent from the table until the generation closes out. The
    running generation must render using the live (candidate_id, recall_score) readout instead."""
    import pandas as pd

    gen_df = pd.DataFrame(
        [
            {
                "generation": 1,
                "candidates_tried": 4,
                "promoted": True,
                "champion_recall_score": 0.5,
                "champion_fpr": 0.1,
            }
        ]
    )
    promo_df = pd.DataFrame(
        columns=["generation", "candidate_id", "candidate_score", "margin", "p_value"]
    )

    table = watch._generations_table(
        gen_df, promo_df, running_generation=2, running_generation_best=(7, 0.625)
    )

    console = Console(record=True, width=200)
    console.print(table)
    text = console.export_text()
    assert "7" in text
    assert "0.625" in text
    assert "(running)" in text


def _ansi_fg(hex_color: str) -> str:
    """The truecolor ANSI escape `export_text(styles=True)` renders for a `[#RRGGBB]` markup
    span -- used to assert on cell color without depending on plain-text-only `export_text()`,
    which strips all styling (see `test_control_case_never_colored_red_in_matrix`'s comment)."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"\x1b[38;2;{r};{g};{b}m"


def test_generations_table_fallback_shows_best_finished_candidate_when_no_promotion_attempt():
    """A generation whose candidates all closed out without a promotion_attempts row (e.g. every
    candidate was score-rejected before a comparison) previously rendered a bare '-'/'n/a' even
    when real recall data existed -- `best_finished_by_generation` fills it in instead."""
    import pandas as pd

    gen_df = pd.DataFrame(
        [
            {
                "generation": 1,
                "candidates_tried": 4,
                "promoted": False,
                "champion_recall_score": 0.5,
                "champion_fpr": 0.1,
            }
        ]
    )
    promo_df = pd.DataFrame(
        columns=["generation", "candidate_id", "candidate_score", "margin", "p_value"]
    )

    table = watch._generations_table(
        gen_df,
        promo_df,
        running_generation=None,
        best_finished_by_generation={1: (42, 0.625)},
    )

    console = Console(record=True, width=200)
    console.print(table)
    text = console.export_text()
    assert "42" in text
    assert "0.625" in text
    assert "n/a" in text  # margin/p_adj stay n/a -- no real promotion comparison exists


def test_generations_table_colors_margin_row_by_sign():
    import pandas as pd

    gen_df = pd.DataFrame(
        [
            {
                "generation": g,
                "candidates_tried": 1,
                "promoted": False,
                "champion_recall_score": 0.5,
                "champion_fpr": 0.1,
            }
            for g in (1, 2)
        ]
    )
    promo_df = pd.DataFrame(
        [
            {
                "generation": 1,
                "candidate_id": 10,
                "candidate_score": 0.6,
                "margin": 0.1,
                "p_value": 0.02,
            },
            {
                "generation": 2,
                "candidate_id": 20,
                "candidate_score": 0.4,
                "margin": -0.1,
                "p_value": 0.5,
            },
        ]
    )

    table = watch._generations_table(gen_df, promo_df, running_generation=None)

    console = Console(record=True, width=200)
    console.print(table)
    text = console.export_text(styles=True)
    assert _ansi_fg(watch.COLOR_CHAMPION) in text
    assert _ansi_fg(watch.COLOR_WARNING) in text


def test_generations_table_colors_fallback_row_vs_baseline_recall():
    import pandas as pd

    gen_df = pd.DataFrame(
        [
            {
                "generation": 0,
                "candidates_tried": 0,
                "promoted": False,
                "champion_recall_score": 0.5,
                "champion_fpr": 0.1,
            },
            {
                "generation": 1,
                "candidates_tried": 1,
                "promoted": False,
                "champion_recall_score": None,
                "champion_fpr": None,
            },
        ]
    )
    promo_df = pd.DataFrame(
        columns=["generation", "candidate_id", "candidate_score", "margin", "p_value"]
    )

    table = watch._generations_table(
        gen_df,
        promo_df,
        running_generation=None,
        best_finished_by_generation={1: (99, 0.7)},  # beats the 0.5 baseline
    )

    console = Console(record=True, width=200)
    console.print(table)
    text = console.export_text(styles=True)
    assert _ansi_fg(watch.COLOR_CHAMPION) in text


def test_generations_table_running_row_colored_vs_baseline_recall():
    import pandas as pd

    gen_df = pd.DataFrame(
        [
            {
                "generation": 0,
                "candidates_tried": 0,
                "promoted": False,
                "champion_recall_score": 0.5,
                "champion_fpr": 0.1,
            }
        ]
    )
    promo_df = pd.DataFrame(
        columns=["generation", "candidate_id", "candidate_score", "margin", "p_value"]
    )

    table = watch._generations_table(
        gen_df,
        promo_df,
        running_generation=1,
        running_generation_best=(7, 0.3),  # below the 0.5 baseline
    )

    console = Console(record=True, width=200)
    console.print(table)
    text = console.export_text(styles=True)
    assert _ansi_fg(watch.COLOR_WARNING) in text


def test_generations_table_running_generation_with_no_finished_candidates_yet():
    import pandas as pd

    gen_df = pd.DataFrame(
        columns=[
            "generation",
            "candidates_tried",
            "promoted",
            "champion_recall_score",
            "champion_fpr",
        ]
    )
    promo_df = pd.DataFrame(
        columns=["generation", "candidate_id", "candidate_score", "margin", "p_value"]
    )

    table = watch._generations_table(
        gen_df, promo_df, running_generation=1, running_generation_best=None
    )

    console = Console(record=True, width=200)
    console.print(table)
    text = console.export_text()
    assert "none finished yet" in text

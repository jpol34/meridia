"""P2-2's seed extract/verify round trip.

The property under test is narrow and load-bearing: a published `baseline_cache` seed must carry
a schema plus exactly one `baseline_cache` row and NOTHING else. A seed that also carries
`runs`/`generations`/`candidates` rows makes `get_resumable_champion` fire, makes auto-carry-over
fire, and leaks `seen_source_hashes` across the A/B boundary -- and nothing downstream raises, so
the arm completes and produces plausible numbers. That is exactly the class of failure that has
to be caught by a test rather than by reading the resulting run.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from meridia.evolution.store import EvolutionStore

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from verify_baseline_seed import verify  # noqa: E402

_SCOPE_KEY = "manifesthash123:42:funnelhash456"

_VAL_ROWS = [
    {
        "tic_id": "v0",
        "seed": 42,
        "case": "weak",
        "injected_rp_rs": 0.05,
        "true_period_days": 3.5,
        "recovered_period_days": 3.5,
        "status": "exact",
        "top_score": 12.0,
    },
    {
        "tic_id": "v0",
        "seed": 42,
        "case": "control",
        "injected_rp_rs": None,
        "true_period_days": None,
        "recovered_period_days": None,
        "status": None,
        "top_score": 3.0,
    },
]


def _make_source_db(path: Path, *, with_run_state: bool = True) -> None:
    store = EvolutionStore(path)
    store.init_schema()
    store.close()
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO baseline_cache (cache_key, manifest_hash, seed, funnel_config_hash, "
        "dev_score, val_score, val_raw_rows, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            _SCOPE_KEY,
            "manifesthash123",
            42,
            "funnelhash456",
            0.625,
            0.5,
            json.dumps(_VAL_ROWS),
            "2026-09-08T00:00:00Z",
        ),
    )
    if with_run_state:
        # The contamination a naive "copy the DB and delete some rows" approach would ship.
        conn.execute(
            "INSERT INTO runs (run_id, started_at, seed) VALUES (?, ?, ?)",
            ("run-1", "2026-09-08T00:00:00Z", 42),
        )
    conn.commit()
    conn.close()


def _run_extract(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "extract_baseline_cache.py"), *args],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )


def test_extracted_seed_carries_only_the_baseline_row(tmp_path):
    src = tmp_path / "evolve.db"
    _make_source_db(src)
    out = tmp_path / "seed" / "evolve.db"

    result = _run_extract(str(src), _SCOPE_KEY, str(out))
    assert result.returncode == 0, result.stderr
    assert out.exists()

    conn = sqlite3.connect(out)
    tables = [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if not r[0].startswith("sqlite_")
    ]
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    conn.close()

    assert counts["baseline_cache"] == 1
    # Every other table -- including `runs`, which the source DB definitely had a row in.
    assert {t: n for t, n in counts.items() if t != "baseline_cache" and n} == {}
    assert verify(out, _SCOPE_KEY) == []


def test_source_run_state_is_not_carried_even_though_it_exists(tmp_path):
    """The source DB has a `runs` row; the seed must not. This is the difference between building
    a fresh schema and copying-then-deleting, and it is the whole safety argument."""
    src = tmp_path / "evolve.db"
    _make_source_db(src, with_run_state=True)
    out = tmp_path / "seed.db"
    assert _run_extract(str(src), _SCOPE_KEY, str(out)).returncode == 0

    conn = sqlite3.connect(out)
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
    conn.close()


def test_verify_rejects_a_seed_carrying_run_rows(tmp_path):
    """A full-DB copy must be rejected by the verifier, since that is the failure mode the
    verifier exists for -- and it is checked on the consuming side too, not only at publish."""
    db = tmp_path / "contaminated.db"
    _make_source_db(db, with_run_state=True)

    problems = verify(db, _SCOPE_KEY)
    assert problems
    assert any("runs has 1 row" in p for p in problems)


def test_verify_rejects_a_null_dev_score(tmp_path):
    """A cached baseline row with dev_score=NULL silently zeroes the stage-2 dev gate in every
    consuming arm. ensure_baseline_rows refuses to write one; refuse to ship one."""
    db = tmp_path / "partial.db"
    store = EvolutionStore(db)
    store.init_schema()
    store.close()
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO baseline_cache (cache_key, manifest_hash, seed, funnel_config_hash, "
        "dev_score, val_score, val_raw_rows, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (_SCOPE_KEY, "m", 42, "f", None, 0.5, json.dumps(_VAL_ROWS), "2026-09-08T00:00:00Z"),
    )
    conn.commit()
    conn.close()

    assert any("dev_score=NULL" in p for p in verify(db))


def test_verify_rejects_a_seed_with_no_control_rows(tmp_path):
    """The F(q) threshold rests on the control sample; a seed without control rows would seed a
    baseline whose threshold is not comparable to candidates'."""
    db = tmp_path / "nocontrol.db"
    store = EvolutionStore(db)
    store.init_schema()
    store.close()
    injected_only = [r for r in _VAL_ROWS if r["case"] != "control"]
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO baseline_cache (cache_key, manifest_hash, seed, funnel_config_hash, "
        "dev_score, val_score, val_raw_rows, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (_SCOPE_KEY, "m", 42, "f", 0.6, 0.5, json.dumps(injected_only), "2026-09-08T00:00:00Z"),
    )
    conn.commit()
    conn.close()

    assert any("no control rows" in p for p in verify(db))


def test_verify_rejects_a_scope_key_mismatch(tmp_path):
    db = tmp_path / "seed.db"
    src = tmp_path / "src.db"
    _make_source_db(src, with_run_state=False)
    assert _run_extract(str(src), _SCOPE_KEY, str(db)).returncode == 0

    assert verify(db, "some-other-scope") != []
    assert verify(db, _SCOPE_KEY) == []


def test_extract_refuses_an_unknown_scope_key(tmp_path):
    src = tmp_path / "evolve.db"
    _make_source_db(src)
    result = _run_extract(str(src), "not-a-real-key", str(tmp_path / "out.db"))
    assert result.returncode != 0
    assert "no baseline_cache row" in result.stderr


def test_extract_refuses_to_overwrite_an_existing_output(tmp_path):
    src = tmp_path / "evolve.db"
    _make_source_db(src)
    out = tmp_path / "out.db"
    out.write_text("not a database")
    result = _run_extract(str(src), _SCOPE_KEY, str(out))
    assert result.returncode != 0
    assert "refusing to overwrite" in result.stderr


def test_verify_reports_a_missing_file_rather_than_raising(tmp_path):
    assert verify(tmp_path / "nope.db") == [f"{tmp_path / 'nope.db'} does not exist"]


@pytest.mark.parametrize("with_run_state", [True, False])
def test_extracted_row_values_round_trip_exactly(tmp_path, with_run_state):
    """The seeded arm must compute with the identical baseline the source arm did -- so the
    frozen floats and the serialized rows have to survive extraction byte-for-byte."""
    src = tmp_path / "evolve.db"
    _make_source_db(src, with_run_state=with_run_state)
    out = tmp_path / "seed.db"
    assert _run_extract(str(src), _SCOPE_KEY, str(out)).returncode == 0

    def _row(path: Path):
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        try:
            return dict(
                conn.execute(
                    "SELECT * FROM baseline_cache WHERE cache_key = ?", (_SCOPE_KEY,)
                ).fetchone()
            )
        finally:
            conn.close()

    assert _row(out) == _row(src)

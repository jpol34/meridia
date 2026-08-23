from __future__ import annotations

import pytest

from transitforge.evolution.run_health import count_anomalous_null_status
from transitforge.evolution.store import EvolutionStore


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


def test_counts_only_injected_unclassified_rows_not_legitimate_controls(store):
    # Legitimate control row: no injection, status left NULL by design (funnel.py::_emit_event),
    # score/elapsed_seconds still populated.
    store.insert_evaluation_event(
        "run1", 1, 5, "TIC1", "control", 0, "stage3", None, 0.1, 1.0, injected_rp_rs=None
    )
    # Genuinely anomalous row: an injected case that never got classified.
    store.insert_evaluation_event(
        "run1", 1, 5, "TIC2", "weak", 1, "stage3", None, 0.4, 1.0, injected_rp_rs=0.05
    )
    # A normal classified injected row -- should never be counted either way.
    store.insert_evaluation_event(
        "run1", 1, 5, "TIC3", "weak", 2, "stage3", "exact", 0.9, 1.0, injected_rp_rs=0.05
    )

    assert count_anomalous_null_status(store._conn, "run1") == 1
    assert count_anomalous_null_status(store._conn, "run1", generation=1) == 1
    assert count_anomalous_null_status(store._conn, "run1", generation=2) == 0
    assert count_anomalous_null_status(store._conn, "other-run") == 0

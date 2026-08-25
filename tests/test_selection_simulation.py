from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from meridia.evolution.archive import SelectionConfig
from meridia.evolution.selection_simulation import (
    gini,
    load_final_archive_fitnesses,
    simulate_configs,
    top_n_share,
)
from meridia.evolution.store import EvolutionStore

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "pilot_archive_fitnesses.json"


def test_top_n_share():
    probs = np.array([0.5, 0.3, 0.1, 0.1])
    assert top_n_share(probs, 1) == pytest.approx(0.5)
    assert top_n_share(probs, 2) == pytest.approx(0.8)


def test_gini_zero_for_uniform_distribution():
    probs = np.array([0.25, 0.25, 0.25, 0.25])
    assert gini(probs) == pytest.approx(0.0, abs=1e-9)


def test_gini_higher_for_concentrated_distribution():
    uniform = np.array([0.25, 0.25, 0.25, 0.25])
    concentrated = np.array([0.9, 0.05, 0.03, 0.02])
    assert gini(concentrated) > gini(uniform)


def test_simulate_configs_returns_empty_for_empty_archive():
    """Regression test: an empty fitnesses array (e.g. very early in a run before any cluster is
    active) must not crash -- _softmax_probs' logits.max() has no empty-array guard."""
    config = SelectionConfig()
    assert simulate_configs(np.array([]), [("current", config)]) == []


def test_simulate_configs_uses_same_temperature_schedule_as_archive(monkeypatch):
    """Load-bearing check: the simulation must call the exact same `anneal_temperature` the live
    sampler uses, not an independently-drifting reimplementation."""
    import meridia.evolution.selection_simulation as sim_module

    calls = []
    original = sim_module.anneal_temperature

    def _spy(config, generation):
        calls.append((config, generation))
        return original(config, generation)

    monkeypatch.setattr(sim_module, "anneal_temperature", _spy)
    simulate_configs(np.array([0.5, 0.3]), [("current", SelectionConfig())], generation=5)
    assert len(calls) == 1
    assert calls[0][1] == 5


def test_simulate_configs_flatter_config_reduces_concentration():
    fitnesses = np.array([0.6, 0.5, 0.4, 0.3])
    greedy = SelectionConfig(temperature_initial=0.10, temperature_min=0.02, anneal_generations=12)
    flatter = SelectionConfig(temperature_initial=0.25, temperature_min=0.05, anneal_generations=12)
    results = simulate_configs(fitnesses, [("current", greedy), ("flatter", flatter)], generation=1)
    current, flat = results
    assert current.top2_share > flat.top2_share
    assert current.gini > flat.gini


def test_retuned_temperature_reduces_concentration_over_real_pilot_archive():
    """Justifies configs/selection.yaml's 2026-08-24 temperature_initial 0.10 -> 0.25 change
    (temperature_min 0.02 -> 0.05) against the real archive fitness spread from a post-redesign
    pilot run (a720b8a72b624ef08f552d2aad7f1b92, 32 entries incl. baseline -- see the fixture and
    configs/selection.yaml's own comment for full provenance), not a synthetic spread."""
    fitnesses = np.array(json.loads(FIXTURE_PATH.read_text()))
    assert len(fitnesses) == 32

    old = SelectionConfig(temperature_initial=0.10, temperature_min=0.02, anneal_generations=12)
    new = SelectionConfig(temperature_initial=0.25, temperature_min=0.05, anneal_generations=12)

    for generation in (1, 6, 12):
        old_result, new_result = simulate_configs(
            fitnesses, [("old", old), ("new", new)], generation=generation
        )
        assert new_result.top2_share < old_result.top2_share
        assert new_result.gini < old_result.gini


def test_load_final_archive_fitnesses_excludes_reference_and_evicted(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run(
        "run1",
        "2026-08-23T00:00:00",
        8,
        4,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )

    store.insert_archive_entry(
        "mh1:fh1:42", "sig-active", 1, 0.5, 0.1, None, None, None, 10, "active", 1, "run1"
    )
    store.insert_archive_entry(
        "mh1:fh1:42", "sig-baseline", None, 0.3, 0.1, None, None, None, 10, "baseline", 0, "run1"
    )
    store.insert_archive_entry(
        "mh1:fh1:42", "sig-reference", None, 0.9, 0.1, None, None, None, 10, "reference", 1, "run1"
    )
    evicted_id = store.insert_archive_entry(
        "mh1:fh1:42", "sig-evicted", 2, 0.1, 0.1, None, None, None, 10, "active", 1, "run1"
    )
    store.evict_archive_entry(evicted_id)

    fitnesses = load_final_archive_fitnesses(db_path, "run1")
    store.close()

    assert sorted(fitnesses.tolist()) == pytest.approx([0.3, 0.5])


def test_load_final_archive_fitnesses_scoped_by_manifest_not_run_id(tmp_path):
    """Regression test: entries inserted under a DIFFERENT run_id (the shared baseline, or an
    earlier run in a resumed chain) but the same (manifest, funnel_config) scope must still be
    found for the queried run -- see the function's docstring for why filtering by run_id alone
    is wrong."""
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run(
        "run-resumed",
        "2026-08-23T00:00:00",
        8,
        4,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )

    store.insert_archive_entry(
        "mh1:fh1:42",
        "sig-baseline",
        None,
        0.199,
        0.1,
        None,
        None,
        None,
        0,
        "baseline",
        0,
        "reference-benchmark",
    )
    store.insert_archive_entry(
        "mh1:fh1:42", "sig-earlier", 1, 0.4, 0.1, None, None, None, 10, "active", 1, "earlier-run"
    )

    fitnesses = load_final_archive_fitnesses(db_path, "run-resumed")
    store.close()

    assert sorted(fitnesses.tolist()) == pytest.approx([0.199, 0.4])


def test_load_final_archive_fitnesses_no_scope_returns_empty(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run-legacy", "2026-08-23T00:00:00", 8, 4, "claude-sonnet-5", "smoke", 42)

    fitnesses = load_final_archive_fitnesses(db_path, "run-legacy")
    store.close()

    assert fitnesses.tolist() == []


def test_load_final_archive_fitnesses_isolated_by_seed(tmp_path):
    """Two runs sharing manifest/funnel_config but differing only in seed must not pool archive
    fitnesses -- their behavioral-signature universes are computed over different (tic_id, seed,
    case) items, so comparing/mixing them would be an apples-to-oranges comparison."""
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run(
        "run-seed-1",
        "2026-08-23T00:00:00",
        8,
        4,
        "claude-sonnet-5",
        "smoke",
        1,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )
    store.insert_run(
        "run-seed-2",
        "2026-08-23T00:00:00",
        8,
        4,
        "claude-sonnet-5",
        "smoke",
        2,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )
    store.insert_archive_entry(
        "mh1:fh1:1", "sig-active-1", 1, 0.5, 0.1, None, None, None, 10, "active", 1, "run-seed-1"
    )
    store.insert_archive_entry(
        "mh1:fh1:2", "sig-active-2", 1, 0.7, 0.1, None, None, None, 10, "active", 1, "run-seed-2"
    )

    fitnesses_1 = load_final_archive_fitnesses(db_path, "run-seed-1")
    fitnesses_2 = load_final_archive_fitnesses(db_path, "run-seed-2")
    store.close()

    assert fitnesses_1.tolist() == pytest.approx([0.5])
    assert fitnesses_2.tolist() == pytest.approx([0.7])

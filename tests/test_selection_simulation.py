from __future__ import annotations

import numpy as np
import pytest

from transitforge.evolution.archive import SelectionConfig
from transitforge.evolution.selection_simulation import (
    gini,
    load_final_archive_fitnesses,
    simulate_configs,
    top_n_share,
)
from transitforge.evolution.store import EvolutionStore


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
    import transitforge.evolution.selection_simulation as sim_module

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


def test_load_final_archive_fitnesses_excludes_reference_and_evicted(tmp_path):
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()

    store.insert_archive_entry(
        "scope1", "sig-active", 1, 0.5, 0.1, None, None, None, 10, "active", 1, "run1"
    )
    store.insert_archive_entry(
        "scope1", "sig-baseline", None, 0.3, 0.1, None, None, None, 10, "baseline", 0, "run1"
    )
    store.insert_archive_entry(
        "scope1", "sig-reference", None, 0.9, 0.1, None, None, None, 10, "reference", 1, "run1"
    )
    evicted_id = store.insert_archive_entry(
        "scope1", "sig-evicted", 2, 0.1, 0.1, None, None, None, 10, "active", 1, "run1"
    )
    store.evict_archive_entry(evicted_id)

    fitnesses = load_final_archive_fitnesses(db_path, "run1")
    store.close()

    assert sorted(fitnesses.tolist()) == pytest.approx([0.3, 0.5])

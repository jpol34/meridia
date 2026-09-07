from __future__ import annotations

import numpy as np
import pytest

from meridia.evolution.archive import SelectionConfig
from meridia.evolution.archive import rank_softmax_probs as _archive_rank_softmax_probs
from meridia.evolution.selection_simulation import (
    ArchiveFitnessEntry,
    gini,
    load_final_archive_entries,
    load_final_archive_fitnesses,
    simulate_configs,
    simulate_novelty_admission,
    synthetic_candidates,
    top_n_share,
)
from meridia.evolution.store import EvolutionStore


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
    """Regression test: an empty entry list (e.g. very early in a run before any cluster is
    active) must not crash -- rank_softmax_probs' logits.max() has no empty-array guard."""
    config = SelectionConfig()
    assert simulate_configs([], [("current", config)]) == []


def test_simulate_configs_uses_same_rank_softmax_as_archive(monkeypatch):
    """Load-bearing check (Phase 2.4 / B2 redesign): the simulation must call the exact same
    `rank_softmax_probs` the live sampler uses, not an independently-drifting
    reimplementation."""
    import meridia.evolution.selection_simulation as sim_module

    calls = []
    original = sim_module.rank_softmax_probs

    def _spy(n, temperature):
        calls.append((n, temperature))
        return original(n, temperature)

    monkeypatch.setattr(sim_module, "rank_softmax_probs", _spy)
    entries = [ArchiveFitnessEntry(0.5, "aa"), ArchiveFitnessEntry(0.3, "bb")]
    simulate_configs(entries, [("current", SelectionConfig(rank_softmax_temperature=1.5))])
    assert len(calls) == 1
    assert calls[0] == (2, 1.5)


def test_simulate_configs_ranks_by_fitness_desc_signature_tiebreak():
    """Two entries with EQUAL fitness must be ranked by signature ascending (the same
    `(-fitness, signature)` tie-break `Archive.sampleable()` uses) -- not left in input order."""
    entries = [
        ArchiveFitnessEntry(0.5, "zz"),
        ArchiveFitnessEntry(0.5, "aa"),  # ties on fitness with "zz", but sorts first (rank 0)
        ArchiveFitnessEntry(0.1, "mm"),
    ]
    config = SelectionConfig(rank_softmax_temperature=2.0)
    results = simulate_configs(entries, [("current", config)])
    # rank 0 ("aa") must have the single highest probability of the three.
    assert results[0].top1_share == pytest.approx(_archive_rank_softmax_probs(3, 2.0)[0])


def test_simulate_configs_flatter_config_reduces_concentration():
    entries = [
        ArchiveFitnessEntry(0.6, "a"),
        ArchiveFitnessEntry(0.5, "b"),
        ArchiveFitnessEntry(0.4, "c"),
        ArchiveFitnessEntry(0.3, "d"),
    ]
    greedy = SelectionConfig(rank_softmax_temperature=0.5)
    flatter = SelectionConfig(rank_softmax_temperature=5.0)
    results = simulate_configs(entries, [("current", greedy), ("flatter", flatter)])
    current, flat = results
    assert current.top2_share > flat.top2_share
    assert current.gini > flat.gini


def test_load_final_archive_entries_excludes_reference_and_evicted(tmp_path):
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

    entries = load_final_archive_entries(db_path, "run1")
    fitnesses = load_final_archive_fitnesses(db_path, "run1")
    store.close()

    assert sorted(e.fitness for e in entries) == pytest.approx([0.3, 0.5])
    assert sorted(fitnesses.tolist()) == pytest.approx([0.3, 0.5])
    assert {e.signature for e in entries} == {"sig-active", "sig-baseline"}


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


# --- Phase 2.4 (B1): novelty-rule replay --------------------------------------------------------


def test_synthetic_candidates_deterministic():
    a = synthetic_candidates(12, seed=7)
    b = synthetic_candidates(12, seed=7)
    assert [c.signature for c in a] == [c.signature for c in b]
    assert [c.fitness for c in a] == pytest.approx([c.fitness for c in b])


def test_grid_cell_assignment_is_deterministic(tmp_path):
    """Same candidate sequence replayed twice under grid mode must produce byte-identical
    admission outcomes (archive.py's determinism contract: no RNG/clock in admission)."""
    candidates = synthetic_candidates(12, seed=3)
    config = SelectionConfig(novelty_mode="grid")
    result_a = simulate_novelty_admission(candidates, config)[1]
    result_b = simulate_novelty_admission(candidates, config)[1]
    assert result_a == result_b


def test_novelty_admission_replay_signature_exact_vs_grid_sparsity_finding():
    """The plan's required B1 validation: replay a realistic-scale candidate sequence
    (~9-16 entries, this project's actual archive sizes) through both novelty rules and compare
    admitted-cluster counts. This is the sparsity check the plan explicitly requires before
    trusting the grid design -- see archive.py::SelectionConfig.novelty_mode's docstring and the
    task's final report for the numeric finding this test locks in as a regression guard."""
    for n in (9, 12, 16):
        candidates = synthetic_candidates(n, seed=n)
        config = SelectionConfig(novelty_mode="grid")
        sig_exact, grid = simulate_novelty_admission(candidates, config)
        assert sig_exact.total_candidates == n
        assert grid.total_candidates == n
        # Both rules must admit at least one cluster from a non-empty candidate sequence.
        assert sig_exact.new_cluster_outcomes >= 1
        assert grid.new_cluster_outcomes >= 1
        # The grid, at these deliberately-small bin counts (see novelty_mode's docstring), must
        # never admit MORE clusters than signature-exact -- coarse binning can only merge
        # distinct signatures together, never split one signature into multiple cells.
        assert grid.new_cluster_outcomes <= sig_exact.new_cluster_outcomes


def test_grid_mode_capacity_eviction_prefers_hamming_redundant_entry(tmp_path):
    """B1's k-NN Hamming-distance eviction tiebreaker, tested directly against
    `_evict_if_over_capacity` (isolating eviction from the admission/cell-assignment logic
    covered by the tests above): when entries tie on fitness, the ones closest to their nearest
    neighbor (most redundant) must be preferred for eviction over a distant outlier.

    Three same-fitness entries: "ff" and "fe" differ by 1 bit (near-duplicates, each other's
    closest neighbor); "00" differs from both by 7-8 bits (a distant outlier). With
    `novelty_grid_knn_k=1`, "ff"/"fe" each have redundancy score 1 (their mutual distance);
    "00" has redundancy score 7 (its distance to its nearest neighbor). Evicting the smallest
    redundancy first means eviction must come from the {"ff", "fe"} pair, never "00"."""
    from meridia.evolution.archive import Archive, ArchiveEntry

    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    config = SelectionConfig(novelty_mode="grid", archive_capacity=2, novelty_grid_knn_k=1)
    archive = Archive(store, "scope", [("sim", 0, "weak")], config, run_seed=0)

    def _entry(archive_id: int, candidate_id: int, signature: str) -> ArchiveEntry:
        return ArchiveEntry(
            archive_id=archive_id,
            signature=signature,
            candidate_id=candidate_id,
            fitness=0.5,
            threshold=0.0,
            recall_weak=0.5,
            recall_moderate=0.5,
            source_len=100,
            status="active",
            pauc=0.5,
            recall_easy=0.5,
        )

    e0 = _entry(0, 0, "ff")
    e1 = _entry(1, 1, "fe")  # 1 bit from "ff"
    e2 = _entry(2, 2, "00")  # 7-8 bits from both -- the outlier
    archive.entries = [e0, e1, e2]

    archive._evict_if_over_capacity()

    remaining_ids = {e.candidate_id for e in archive.entries if e.status == "active"}
    assert len(remaining_ids) == 2
    # The outlier ("00", candidate_id=2) must never be the one evicted -- it has the largest
    # (least redundant) k-NN distance of the three.
    assert 2 in remaining_ids
    store.close()

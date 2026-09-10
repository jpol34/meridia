"""Tests for the behavioral-signature archive (evolution/archive.py) and the end-to-end
determinism contract: two runs replaying identical LLM responses must produce identical archive
states (keyed by signature), promotion decisions, and parent samples -- the executable form of
the plan's "deterministic methodology" guarantee. Timestamps and autoincrement ids are excluded
from comparison by construction (compared keys never include them)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from meridia.evolution import loop as loop_module
from meridia.evolution.archive import Archive, SelectionConfig
from meridia.evolution.budgets import Budgets
from meridia.evolution.fitness import item_universe_from_rows, score_rows
from meridia.evolution.funnel import FunnelConfig
from meridia.evolution.loop import run_evolution
from meridia.evolution.store import EvolutionStore
from meridia.llm.provider import LLMResponse
from tests.test_evolution_loop import (
    _PRICING,
    _manifest,
    _passing_funnel_result,
    _patch_baseline,
)


def _rows(
    recovered: set[int], control_score: float = 5.0, signal_score: float = 50.0
) -> list[dict]:
    """8 injected items over 2 stars x 2 seeds x 2 cases, plus controls for both stars."""
    items = [
        (tic, sd, case) for sd in (1, 1001) for case in ("weak", "moderate") for tic in ("v0", "v1")
    ]
    rows = [
        {
            "tic_id": tic,
            "seed": sd,
            "case": case,
            "status": "exact" if i in recovered else "not_recovered",
            "top_score": signal_score if i in recovered else signal_score * 0.1,
        }
        for i, (tic, sd, case) in enumerate(items)
    ]
    rows += [
        {
            "tic_id": tic,
            "seed": 1 + 500_000 * i,
            "case": "control",
            "status": None,
            "top_score": control_score,
        }
        for tic in ("v0", "v1")
        for i in range(4)
    ]
    return rows


@pytest.fixture
def archive_env(tmp_path):
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])
    archive = Archive(store, "scope-a", universe, SelectionConfig(), run_seed=42)
    archive.seed_baseline(baseline_rows, "run-1")
    yield store, archive, universe
    store.close()


def _insert_candidate(store, source: str) -> int:
    return store.insert_candidate(1, None, "h", source, "stage3", run_id="run-1")


def test_new_behavior_is_new_cluster(archive_env):
    store, archive, _ = archive_env
    cid = _insert_candidate(store, "x" * 100)
    outcome = archive.insert(cid, archive.score(_rows({0, 1})), "x" * 100, "h", 1, "run-1")
    assert outcome == "new_cluster"
    assert len(archive.sampleable()) == 2


def test_same_behavior_shorter_source_replaces_representative(archive_env):
    store, archive, _ = archive_env
    long_id = _insert_candidate(store, "y" * 200)
    archive.insert(long_id, archive.score(_rows({0, 1})), "y" * 200, "h", 1, "run-1")

    short_id = _insert_candidate(store, "z" * 50)
    outcome = archive.insert(
        short_id, archive.score(_rows({0, 1}, signal_score=99.0)), "z" * 50, "h2", 1, "run-1"
    )
    assert outcome == "replaced_representative"

    entry = next(e for e in archive.entries if e.candidate_id == short_id)
    assert entry.source_len == 50

    longer_id = _insert_candidate(store, "w" * 500)
    assert (
        archive.insert(longer_id, archive.score(_rows({0, 1})), "w" * 500, "h3", 1, "run-1")
        == "cluster_member"
    )


def test_baseline_cluster_representative_is_never_undercut(archive_env):
    store, archive, _ = archive_env
    cid = _insert_candidate(store, "q" * 10)
    # Same behavior as baseline (nothing recovered) -> baseline's cluster; source_len=0 sentinel
    # means no candidate can replace the baseline as representative.
    outcome = archive.insert(cid, archive.score(_rows(set())), "q" * 10, "h", 1, "run-1")
    assert outcome == "cluster_member"
    baseline_entry = next(e for e in archive.entries if e.is_baseline)
    assert baseline_entry.candidate_id is None


def test_eviction_removes_lowest_fitness_never_baseline(tmp_path):
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])
    archive = Archive(store, "s", universe, SelectionConfig(archive_capacity=3), run_seed=1)
    archive.seed_baseline(baseline_rows, "r")

    ids = []
    for recovered in ({0}, {0, 1}, {0, 1, 2}):
        cid = store.insert_candidate(1, None, "h", "s" * len(recovered), "stage3", run_id="r")
        ids.append(cid)
        archive.insert(cid, archive.score(_rows(recovered)), "s" * len(recovered), "h", 1, "r")

    # Capacity 3 = baseline + two actives; the {0} cluster (lowest F) must have been evicted.
    active_ids = {e.candidate_id for e in archive.sampleable()}
    assert None in active_ids  # baseline survives
    assert ids[0] not in active_ids
    assert ids[1] in active_ids and ids[2] in active_ids

    evicted = store._conn.execute(
        "SELECT status FROM archive WHERE candidate_id = ?", (ids[0],)
    ).fetchone()
    assert evicted["status"] == "evicted"
    store.close()


def test_temperature_is_fixed_not_annealed(archive_env):
    """Phase 2.4 (B2): rank-softmax temperature is a fixed config value, no anneal schedule --
    `temperature(generation)` must return the same value regardless of `generation`."""
    _, archive, _ = archive_env
    t1 = archive.temperature(1)
    t_mid = archive.temperature(7)
    t_late = archive.temperature(100)
    assert t1 == t_mid == t_late == pytest.approx(archive.config.rank_softmax_temperature)


def test_sampling_is_deterministic_and_pressure_favors_fitness(archive_env):
    store, archive, _ = archive_env
    for recovered, src in (({0, 1, 2, 3, 4, 5}, "a" * 10), ({0}, "b" * 10)):
        cid = _insert_candidate(store, src)
        archive.insert(cid, archive.score(_rows(recovered)), src, "h", 1, "run-1")

    first = archive.sample_parents(1, 0)
    second = archive.sample_parents(1, 0)
    assert (first[0].signature, first[1].signature if first[1] else None) == (
        second[0].signature,
        second[1].signature if second[1] else None,
    )

    best_sig = archive.best().signature
    hits = sum(archive.sample_parents(1, slot)[0].signature == best_sig for slot in range(200))
    # rank-softmax at the default T=2.0 over 3 pool entries gives the rank-0 (best) cluster
    # probability ~0.507 (hand-computed: softmax([-0/2, -1/2, -2/2]) -> [0.507, 0.307, 0.186]) --
    # clearly favored over a uniform 1/3, without collapsing onto it entirely.
    assert hits > 80


def test_rank_softmax_probs_deterministic():
    from meridia.evolution.archive import rank_softmax_probs

    p1 = rank_softmax_probs(3, 2.0)
    p2 = rank_softmax_probs(3, 2.0)
    assert (p1 == p2).all()
    assert p1.sum() == pytest.approx(1.0)


def test_rank_softmax_probs_hand_computed():
    """Known small pool, hand-computed expected probs (Track B's B2 test requirement)."""
    import numpy as np

    from meridia.evolution.archive import rank_softmax_probs

    T = 2.0
    logits = np.array([-0 / T, -1 / T, -2 / T])
    expected = np.exp(logits) / np.exp(logits).sum()
    probs = rank_softmax_probs(3, T)
    assert probs == pytest.approx(expected)
    # rank 0 (fittest) must always have the highest probability at any positive temperature.
    assert probs[0] > probs[1] > probs[2]


def test_rank_softmax_probs_lower_temperature_concentrates_on_best():
    from meridia.evolution.archive import rank_softmax_probs

    p_low_temp = rank_softmax_probs(3, 0.5)
    p_high_temp = rank_softmax_probs(3, 5.0)
    assert p_low_temp[0] > p_high_temp[0]
    top2_low = float(np.sort(p_low_temp)[-2:].sum())
    top2_high = float(np.sort(p_high_temp)[-2:].sum())
    assert top2_low > top2_high


def test_rank_softmax_probs_is_scale_invariant_to_fitness_magnitude():
    """The whole point of B2: probabilities depend only on RANK, never on how spread out or
    converged the underlying fitness values are -- two pools with wildly different fitness
    magnitudes but the same size get identical probabilities at a fixed temperature."""
    from meridia.evolution.archive import rank_softmax_probs

    p_a = rank_softmax_probs(4, 2.0)
    p_b = rank_softmax_probs(4, 2.0)
    assert (p_a == p_b).all()


def test_sample_parents_and_rank_softmax_probs_are_the_same_function(archive_env, monkeypatch):
    """Load-bearing check: `sample_parents` must call the exact same `rank_softmax_probs` a
    simulation would call, not an independently-drifting reimplementation."""
    import meridia.evolution.archive as archive_module

    store, archive, _ = archive_env
    for recovered, src in (({0, 1, 2, 3, 4, 5}, "a" * 10), ({0}, "b" * 10)):
        cid = _insert_candidate(store, src)
        archive.insert(cid, archive.score(_rows(recovered)), src, "h", 1, "run-1")

    calls = []
    original = archive_module.rank_softmax_probs

    def _spy(n, temp):
        calls.append((n, temp))
        return original(n, temp)

    monkeypatch.setattr(archive_module, "rank_softmax_probs", _spy)
    archive.sample_parents(1, 0)
    assert len(calls) == 1


def test_best_is_always_includable_under_rank_softmax(archive_env):
    """The `best()`-includable invariant (unchanged by B2): the fittest cluster must have a
    strictly positive sampling probability under rank-softmax, at any archive size."""
    store, archive, _ = archive_env
    for recovered, src in (
        ({0, 1, 2, 3, 4, 5}, "a" * 10),
        ({0, 1}, "b" * 10),
        ({0}, "c" * 10),
    ):
        cid = _insert_candidate(store, src)
        archive.insert(cid, archive.score(_rows(recovered)), src, "h", 1, "run-1")

    best_sig = archive.best().signature
    hits = sum(archive.sample_parents(1, slot)[0].signature == best_sig for slot in range(300))
    assert hits > 0


def test_reference_entries_are_never_sampled(archive_env):
    store, archive, _ = archive_env
    cid = _insert_candidate(store, "tls" * 20)
    archive.insert(
        cid,
        archive.score(_rows(set(range(8)))),
        "tls" * 20,
        "TLS-like",
        1,
        "run-1",
        status="reference",
    )
    assert all(e.status != "reference" for e in archive.sampleable())
    # And it must not be the "best" entry the prompts are steered by.
    assert archive.best().candidate_id != cid


def test_candidate_with_reference_signature_forms_own_cluster(archive_env):
    """A candidate that evolves the reference's exact behavior must NOT be swallowed as a
    "member" of the unsampleable reference cluster -- that would silently discard the best
    possible outcome of the search."""
    store, archive, _ = archive_env
    ref_id = _insert_candidate(store, "tls" * 20)
    archive.insert(
        ref_id,
        archive.score(_rows(set(range(8)))),
        "tls" * 20,
        "TLS-like",
        1,
        "run-1",
        status="reference",
    )

    cand_id = _insert_candidate(store, "evolved" * 10)
    outcome = archive.insert(
        cand_id, archive.score(_rows(set(range(8)))), "evolved" * 10, "h", 2, "run-1"
    )
    assert outcome == "new_cluster"
    assert cand_id in {e.candidate_id for e in archive.sampleable()}


def test_reference_with_existing_active_signature_still_inserted(archive_env):
    """The reference sits outside clustering in the other direction too: sharing an active
    cluster's signature must not merge it away (it has to stay visible on the dashboard) --
    and it must stay unsampleable."""
    store, archive, _ = archive_env
    cand_id = _insert_candidate(store, "active" * 10)
    archive.insert(cand_id, archive.score(_rows({0, 1})), "active" * 10, "h", 1, "run-1")

    n_before = len(archive.entries)
    ref_id = _insert_candidate(store, "tls" * 30)
    outcome = archive.insert(
        ref_id, archive.score(_rows({0, 1})), "tls" * 30, "TLS-like", 1, "run-1", status="reference"
    )
    assert outcome == "new_cluster"
    assert len(archive.entries) == n_before + 1
    assert ref_id not in {e.candidate_id for e in archive.sampleable()}


class _FakeReferenceDetector:
    name = "fake_reference"
    version = "0.0.0"

    def detect(self, time, flux, flux_err=None):  # pragma: no cover -- never called (patched)
        raise AssertionError("test patches the benchmark layer; detect must not run")


def test_run_reference_benchmark_inserts_quarantined_reference(tmp_path, monkeypatch):
    from meridia.evolution.loop import run_reference_benchmark

    _patch_baseline(monkeypatch)
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()

    def _run():
        return run_reference_benchmark(
            _FakeReferenceDetector(),
            "REFSOURCE" * 5,
            "fake reference control",
            store,
            _manifest(),
            Path("."),
            1,
            FunnelConfig(),
            SelectionConfig(),
        )

    report = _run()
    assert report.already_present is False
    assert report.archive_outcome == "new_cluster"
    assert report.fitness_reference is not None and report.fitness_baseline is not None

    scope_rows = store._conn.execute("SELECT status FROM archive").fetchall()
    assert sum(1 for r in scope_rows if r["status"] == "reference") == 1

    # Idempotent: identical source on a re-run inserts nothing new.
    n_candidates = store._conn.execute("SELECT COUNT(*) AS n FROM candidates").fetchone()["n"]
    report2 = _run()
    assert report2.already_present is True and report2.archive_outcome is None
    assert (
        store._conn.execute("SELECT COUNT(*) AS n FROM candidates").fetchone()["n"] == n_candidates
    )
    assert (
        sum(
            1
            for r in store._conn.execute("SELECT status FROM archive").fetchall()
            if r["status"] == "reference"
        )
        == 1
    )

    # Rows cached in reference_cache, NOT baseline_cache -- replay reads baseline_cache rows as
    # "the BLS baseline" and must never see the reference there.
    assert store._conn.execute("SELECT COUNT(*) AS n FROM reference_cache").fetchone()["n"] == 1
    for row_set in store.get_baseline_row_sets():
        assert "fake_reference" not in row_set["cache_key"]

    # Quarantine holds when the archive is reloaded (the pilot's resume path).
    scope = store._conn.execute("SELECT scope_key FROM archive LIMIT 1").fetchone()["scope_key"]
    universe = item_universe_from_rows([_rows(set())])
    reloaded = Archive(store, scope, universe, SelectionConfig(), run_seed=1)
    assert any(e.status == "reference" for e in reloaded.entries)
    assert all(e.status != "reference" for e in reloaded.sampleable())
    store.close()


class _ScriptedLLMProvider:
    """Returns a fixed sequence of distinct valid responses -- the replay stand-in. Thread-safe
    but intended for max_concurrent_candidates=1, where call order is deterministic."""

    model = "fake-model"

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def generate(self, system, messages):
        with self._lock:
            self.calls += 1
            n = self.calls
        text = (
            f"<hypothesis>\nScripted idea {n}.\n</hypothesis>\n\n"
            f"```python\n# scripted candidate {n}\nDETECTOR = None\n```"
        )
        return LLMResponse(text=text, input_tokens=10, output_tokens=10, model=self.model)


def _run_once(tmp_path, name, monkeypatch):
    store = EvolutionStore(tmp_path / f"{name}.db")
    store.init_schema()

    scores = iter([0.25, 0.5, 0.75, 1.0])

    def fake_run_funnel(*a, **kw):
        return _passing_funnel_result(next(scores))

    monkeypatch.setattr(loop_module, "run_funnel", fake_run_funnel)

    run_evolution(
        generations=2,
        population=2,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=_ScriptedLLMProvider(),
        store=store,
        budgets=Budgets(
            max_llm_calls_per_generation=10,
            max_external_spend_usd=1000.0,
            max_concurrent_candidates=1,
        ),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    archive_state = store._conn.execute(
        "SELECT cluster_signature, fitness, source_len, status FROM archive ORDER BY cluster_signature"
    ).fetchall()
    promotions = store._conn.execute(
        "SELECT generation, margin, significant, promoted, test_kind FROM promotion_attempts "
        "ORDER BY generation, candidate_id"
    ).fetchall()
    samples = store._conn.execute(
        "SELECT generation, slot, temperature, rng_key FROM parent_samples ORDER BY generation, slot"
    ).fetchall()
    state = (
        [tuple(r) for r in archive_state],
        [tuple(r) for r in promotions],
        [tuple(r) for r in samples],
    )
    store.close()
    return state


def test_end_to_end_semantic_determinism(tmp_path, monkeypatch):
    """The plan's Phase 3 acceptance: two runs with identical scripted responses produce
    identical archive states (keyed by signature -- no timestamps, no autoincrement ids),
    identical promotion decisions, and identical parent samples per (generation, slot)."""
    _patch_baseline(monkeypatch)
    first = _run_once(tmp_path, "a", monkeypatch)
    _patch_baseline(monkeypatch)
    second = _run_once(tmp_path, "b", monkeypatch)
    assert first == second


def test_insert_persists_pauc_gate_fields_and_round_trips_via_get_active_archive(archive_env):
    store, archive, _ = archive_env
    cid = _insert_candidate(store, "g" * 100)
    archive.insert(
        cid,
        archive.score(_rows({0, 1})),
        "g" * 100,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.717,
        pauc_gated=True,
    )
    entry = next(e for e in archive.entries if e.candidate_id == cid)
    assert entry.pauc == pytest.approx(1.0)
    assert entry.pauc_gated_vs_champion_pauc == pytest.approx(0.717)
    assert entry.pauc_gated is True

    # Round-trip through a fresh Archive instance (forces a real get_active_archive() read).
    reloaded = Archive(store, "scope-a", [], SelectionConfig(), run_seed=42)
    reloaded_entry = next(e for e in reloaded.entries if e.candidate_id == cid)
    assert reloaded_entry.pauc == pytest.approx(1.0)
    assert reloaded_entry.pauc_gated_vs_champion_pauc == pytest.approx(0.717)
    assert reloaded_entry.pauc_gated is True


def test_non_challenger_insert_leaves_pauc_gate_fields_none(archive_env):
    """A candidate inserted without pauc_gated info (the common case -- most inserts aren't
    challengers) must not accidentally set pauc_gated=False; it must stay None ("never
    evaluated"), distinct from a real, computed False."""
    store, archive, _ = archive_env
    cid = _insert_candidate(store, "n" * 100)
    archive.insert(cid, archive.score(_rows({0, 1})), "n" * 100, "h", 1, "run-1")
    entry = next(e for e in archive.entries if e.candidate_id == cid)
    assert entry.pauc is None
    assert entry.pauc_gated is None


def test_replaced_representative_preserves_existing_pauc_gate_flag_when_not_recomputed(
    archive_env,
):
    """A later candidate that replaces a gated representative but wasn't itself evaluated as a
    challenger (pauc_gated left at its None default) must NOT silently clear the existing
    pauc_gated=True flag -- this was a real gap caught during /plan-review."""
    store, archive, _ = archive_env
    long_id = _insert_candidate(store, "y" * 200)
    archive.insert(
        long_id,
        archive.score(_rows({0, 1})),
        "y" * 200,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.717,
        pauc_gated=True,
    )

    short_id = _insert_candidate(store, "z" * 50)
    outcome = archive.insert(
        short_id, archive.score(_rows({0, 1}, signal_score=99.0)), "z" * 50, "h2", 1, "run-1"
    )
    assert outcome == "replaced_representative"

    entry = next(e for e in archive.entries if e.candidate_id == short_id)
    assert entry.pauc_gated is True
    assert entry.pauc == pytest.approx(1.0)

    reloaded = Archive(store, "scope-a", [], SelectionConfig(), run_seed=42)
    reloaded_entry = next(e for e in reloaded.entries if e.candidate_id == short_id)
    assert reloaded_entry.pauc_gated is True


def test_update_archive_representative_guard_matches_in_memory_predicate(archive_env):
    """Phase 0.2 regression test (docs/ROADMAP.md), semantics updated for Phase 1.2
    (docs/phase1_plan_draft.md section 1.2): store.py::update_archive_representative's SQL guard
    used to key off "all three of pauc/pauc_gated_vs_champion_pauc/pauc_gated are None" while
    archive.py's in-memory guard keyed off "pauc_gated is None" alone -- a caller passing pauc=X
    with pauc_gated left at None (a real, if narrow, calling shape: some code path computes pauc
    but never resolves a gate outcome) took the SQL guard's non-None branch and wrote
    pauc_gated=NULL to the DB while the in-memory ArchiveEntry.pauc_gated stayed untouched --
    exactly the PR #43 regression (a previously-set pauc_gated=True flag silently cleared).

    As of Phase 1.2, `pauc` is written independently of the gate triple: a caller supplying
    pauc=0.6 with pauc_gated=None DOES update `pauc` to 0.6 (it's the new representative's own
    pAUC(q), unconditional per the new candidate_id/source_len shape), while the gate triple
    (`pauc_gated`, `pauc_gated_vs_champion_pauc`) is left completely untouched -- still True /
    0.717 from the original insert, never nulled out. Calls store.update_archive_representative
    directly (below Archive.insert, which cannot express this shape -- it forwards pauc_gated
    straight through to both guards identically) to exercise the store-layer guard in
    isolation."""
    store, archive, _ = archive_env
    long_id = _insert_candidate(store, "y" * 200)
    archive.insert(
        long_id,
        archive.score(_rows({0, 1})),
        "y" * 200,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.717,
        pauc_gated=True,
    )
    entry = next(e for e in archive.entries if e.candidate_id == long_id)

    store.update_archive_representative(
        entry.archive_id,
        long_id,
        entry.source_len,
        pauc=0.6,
        pauc_gated_vs_champion_pauc=0.5,
        pauc_gated=None,
    )

    reloaded = Archive(store, "scope-a", [], SelectionConfig(), run_seed=42)
    reloaded_entry = next(e for e in reloaded.entries if e.candidate_id == long_id)
    assert reloaded_entry.pauc_gated is True
    assert reloaded_entry.pauc == pytest.approx(0.6)
    assert reloaded_entry.pauc_gated_vs_champion_pauc == pytest.approx(0.717)


def test_update_archive_representative_all_none_leaves_fields_untouched(archive_env):
    store, archive, _ = archive_env
    long_id = _insert_candidate(store, "y" * 200)
    archive.insert(
        long_id,
        archive.score(_rows({0, 1})),
        "y" * 200,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.717,
        pauc_gated=True,
    )
    entry = next(e for e in archive.entries if e.candidate_id == long_id)

    store.update_archive_representative(entry.archive_id, long_id, entry.source_len)

    reloaded = Archive(store, "scope-a", [], SelectionConfig(), run_seed=42)
    reloaded_entry = next(e for e in reloaded.entries if e.candidate_id == long_id)
    assert reloaded_entry.pauc_gated is True
    assert reloaded_entry.pauc == pytest.approx(1.0)
    assert reloaded_entry.pauc_gated_vs_champion_pauc == pytest.approx(0.717)


def test_non_challenger_insert_persists_pauc_via_fresh_store_read(archive_env):
    """Phase 1.2: `pauc` is now computed unconditionally for every archived candidate, including
    non-challengers -- verified via a FRESH EvolutionStore-backed Archive read, not just
    in-memory `archive.entries` (the exact class of bug Phase 0.2 fixed; a value that only lives
    in memory and never reaches the DB regresses the moment a run resumes)."""
    store, archive, _ = archive_env
    cid = _insert_candidate(store, "np" * 100)
    archive.insert(
        cid,
        archive.score(_rows({0, 1})),
        "np" * 100,
        "h",
        1,
        "run-1",
        pauc=0.42,
    )
    entry = next(e for e in archive.entries if e.candidate_id == cid)
    assert entry.pauc == pytest.approx(0.42)
    assert entry.pauc_gated is None
    assert entry.pauc_gated_vs_champion_pauc is None

    reloaded = Archive(store, "scope-a", [], SelectionConfig(), run_seed=42)
    reloaded_entry = next(e for e in reloaded.entries if e.candidate_id == cid)
    assert reloaded_entry.pauc == pytest.approx(0.42)
    assert reloaded_entry.pauc_gated is None
    assert reloaded_entry.pauc_gated_vs_champion_pauc is None


def test_replaced_representative_overwrites_pauc_but_preserves_gate_flag(archive_env):
    """Phase 1.2: a replace that supplies a new `pauc` (the new representative's own value) but
    no gate triple must overwrite `pauc` (it describes the code now being shown) while leaving an
    existing `pauc_gated=True` flag untouched -- verified in memory AND via a fresh store read."""
    store, archive, _ = archive_env
    long_id = _insert_candidate(store, "y" * 200)
    archive.insert(
        long_id,
        archive.score(_rows({0, 1})),
        "y" * 200,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.717,
        pauc_gated=True,
    )

    short_id = _insert_candidate(store, "z" * 50)
    outcome = archive.insert(
        short_id,
        archive.score(_rows({0, 1}, signal_score=99.0)),
        "z" * 50,
        "h2",
        1,
        "run-1",
        pauc=0.33,
    )
    assert outcome == "replaced_representative"

    entry = next(e for e in archive.entries if e.candidate_id == short_id)
    assert entry.pauc == pytest.approx(0.33)
    assert entry.pauc_gated is True
    assert entry.pauc_gated_vs_champion_pauc == pytest.approx(0.717)

    reloaded = Archive(store, "scope-a", [], SelectionConfig(), run_seed=42)
    reloaded_entry = next(e for e in reloaded.entries if e.candidate_id == short_id)
    assert reloaded_entry.pauc == pytest.approx(0.33)
    assert reloaded_entry.pauc_gated is True
    assert reloaded_entry.pauc_gated_vs_champion_pauc == pytest.approx(0.717)


def test_seed_baseline_sets_baseline_pauc(tmp_path):
    """Phase 1.2 (docs/phase1_plan_draft.md section 7 Q1): the baseline cluster -- present in
    every prompt -- now shows a real pAUC(q) rather than None."""
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])
    archive = Archive(store, "scope-b", universe, SelectionConfig(), run_seed=1)
    archive.seed_baseline(baseline_rows, "run-1")

    baseline_entry = next(e for e in archive.entries if e.is_baseline)
    assert baseline_entry.pauc is not None

    reloaded = Archive(store, "scope-b", [], SelectionConfig(), run_seed=1)
    reloaded_baseline = next(e for e in reloaded.entries if e.is_baseline)
    assert reloaded_baseline.pauc == pytest.approx(baseline_entry.pauc)
    store.close()


def test_seed_baseline_backfills_null_pauc_on_pre_existing_baseline_row(tmp_path):
    """A baseline entry inserted before this field existed (or by a caller that didn't compute
    it) has `pauc IS NULL` in the DB. A later `seed_baseline` call on the same scope (the
    idempotent-resume path) must backfill it rather than leaving it stale forever."""
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])

    # Simulate a legacy baseline row with pauc left NULL (bypass seed_baseline's own pauc
    # computation by inserting directly through the store, as pre-Phase-1.2 code would have).
    scored = score_rows(baseline_rows, SelectionConfig().q, universe)
    store.insert_archive_entry(
        "scope-c",
        scored.signature,
        None,
        scored.fitness,
        scored.q,
        scored.threshold,
        (scored.recall_by_case or {}).get("weak", {}).get("recall"),
        (scored.recall_by_case or {}).get("moderate", {}).get("recall"),
        source_len=0,
        status="baseline",
        generation=0,
        run_id="run-1",
    )

    archive = Archive(store, "scope-c", universe, SelectionConfig(), run_seed=1)
    pre_backfill = next(e for e in archive.entries if e.is_baseline)
    assert pre_backfill.pauc is None

    archive.seed_baseline(baseline_rows, "run-1")
    post_backfill = next(e for e in archive.entries if e.is_baseline)
    assert post_backfill.pauc is not None

    reloaded = Archive(store, "scope-c", [], SelectionConfig(), run_seed=1)
    reloaded_baseline = next(e for e in reloaded.entries if e.is_baseline)
    assert reloaded_baseline.pauc == pytest.approx(post_backfill.pauc)
    store.close()


def test_update_archive_representative_set_clause_matrix(archive_env):
    """Phase 1.2: pauc and the gate triple are independently-gated SET clauses -- exercise all
    four combinations and assert exactly the right columns change each time."""
    store, archive, _ = archive_env

    def _fresh(cid):
        reloaded = Archive(store, "scope-a", [], SelectionConfig(), run_seed=42)
        return next(e for e in reloaded.entries if e.candidate_id == cid)

    # Each candidate below recovers a distinct subset of items -> a distinct behavioral
    # signature -> its own new_cluster entry, rather than clustering together (identical
    # signature + identical source_len would make later inserts "cluster_member" no-ops).

    # neither
    cid_neither = _insert_candidate(store, "m1" * 60)
    archive.insert(
        cid_neither,
        archive.score(_rows({0, 1})),
        "m1" * 60,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.5,
        pauc_gated=True,
    )
    entry = _fresh(cid_neither)
    store.update_archive_representative(entry.archive_id, cid_neither, entry.source_len)
    after = _fresh(cid_neither)
    assert after.pauc == pytest.approx(1.0)
    assert after.pauc_gated is True
    assert after.pauc_gated_vs_champion_pauc == pytest.approx(0.5)

    # pauc-only
    cid_pauc_only = _insert_candidate(store, "m2" * 60)
    archive.insert(
        cid_pauc_only,
        archive.score(_rows({0, 1, 2})),
        "m2" * 60,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.5,
        pauc_gated=True,
    )
    entry = _fresh(cid_pauc_only)
    store.update_archive_representative(entry.archive_id, cid_pauc_only, entry.source_len, pauc=0.7)
    after = _fresh(cid_pauc_only)
    assert after.pauc == pytest.approx(0.7)
    assert after.pauc_gated is True
    assert after.pauc_gated_vs_champion_pauc == pytest.approx(0.5)

    # gate-triple-only
    cid_gate_only = _insert_candidate(store, "m3" * 60)
    archive.insert(
        cid_gate_only,
        archive.score(_rows({0, 1, 2, 3})),
        "m3" * 60,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.5,
        pauc_gated=True,
    )
    entry = _fresh(cid_gate_only)
    store.update_archive_representative(
        entry.archive_id,
        cid_gate_only,
        entry.source_len,
        pauc_gated_vs_champion_pauc=0.9,
        pauc_gated=False,
    )
    after = _fresh(cid_gate_only)
    assert after.pauc == pytest.approx(1.0)
    assert after.pauc_gated is False
    assert after.pauc_gated_vs_champion_pauc == pytest.approx(0.9)

    # both
    cid_both = _insert_candidate(store, "m4" * 60)
    archive.insert(
        cid_both,
        archive.score(_rows({0, 1, 2, 3, 4})),
        "m4" * 60,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.5,
        pauc_gated=True,
    )
    entry = _fresh(cid_both)
    store.update_archive_representative(
        entry.archive_id,
        cid_both,
        entry.source_len,
        pauc=0.2,
        pauc_gated_vs_champion_pauc=0.1,
        pauc_gated=False,
    )
    after = _fresh(cid_both)
    assert after.pauc == pytest.approx(0.2)
    assert after.pauc_gated is False
    assert after.pauc_gated_vs_champion_pauc == pytest.approx(0.1)


def test_pauc_gated_entries_remain_in_sampleable_pool_with_unchanged_weight(archive_env):
    """Regression guard against accidentally 'fixing' sampleable()/sample_parents() to exclude
    or downweight pAUC-gated entries -- deliberately rejected, see Archive.sampleable's
    docstring. A gated entry must (a) appear in the sampleable pool at all, and (b) actually get
    drawn by sample_parents at the frequency its raw fitness/softmax weight predicts -- i.e.
    nothing filters or discounts it based on pauc_gated."""
    store, archive, _ = archive_env
    gated_id = _insert_candidate(store, "gated" * 20)
    scored = archive.score(_rows({0, 1, 2, 3, 4, 5}))
    archive.insert(
        gated_id,
        scored,
        "gated" * 20,
        "h",
        1,
        "run-1",
        pauc=1.0,
        pauc_gated_vs_champion_pauc=0.5,
        pauc_gated=True,
    )
    gated_entry = next(e for e in archive.sampleable() if e.candidate_id == gated_id)
    assert gated_entry.pauc_gated is True

    from meridia.evolution.archive import rank_softmax_probs

    pool = archive.sampleable()
    gated_idx = next(i for i, e in enumerate(pool) if e.candidate_id == gated_id)
    expected_prob = rank_softmax_probs(len(pool), archive.temperature(1))[gated_idx]

    n_draws = 400
    hits = 0
    for slot in range(n_draws):
        parent, inspiration, _temp, _key = archive.sample_parents(1, slot)
        drawn_ids = {parent.candidate_id, inspiration.candidate_id if inspiration else None}
        if gated_id in drawn_ids:
            hits += 1
    empirical_prob_upper_bound = hits / n_draws
    # sample_parents draws 2 without replacement, so the true per-slot inclusion probability is
    # somewhat above single-draw expected_prob -- this is a loose sanity bound (not excluded /
    # not near-zero), not a tight statistical equality check.
    assert empirical_prob_upper_bound > expected_prob * 0.5


def _populate_multi_cluster_archive(store, archive):
    """5 distinct-signature clusters (plus the baseline) -- enough entries that k < len(pool) is a
    real subsample, not a no-op."""
    ids = []
    for i, recovered in enumerate([{0}, {0, 1}, {0, 1, 2}, {0, 1, 2, 3}, {0, 1, 2, 3, 4, 5}]):
        src = chr(ord("a") + i) * (60 + i)
        cid = _insert_candidate(store, src)
        archive.insert(cid, archive.score(_rows(recovered)), src, f"idea {i}", 1, "run-1")
        ids.append(cid)
    return ids


def test_digest_sample_k_none_is_byte_identical_to_full_digest(archive_env):
    """Hard regression requirement (docs/ROADMAP.md Track A / A2): k=None must reproduce today's
    full digest exactly -- every prompt ever rendered before this method existed showed
    `sampleable()` in full."""
    store, archive, _ = archive_env
    _populate_multi_cluster_archive(store, archive)

    sampled = archive.digest_sample(1, 0, None)
    assert [e.archive_id for e in sampled] == [e.archive_id for e in archive.sampleable()]


def test_digest_sample_k_greater_than_pool_returns_full_pool(archive_env):
    """Graceful degradation when the archive is smaller than k -- no crash, no truncation, same
    shape as k=None."""
    store, archive, _ = archive_env
    _populate_multi_cluster_archive(store, archive)

    pool = archive.sampleable()
    sampled = archive.digest_sample(1, 0, len(pool) + 10)
    assert [e.archive_id for e in sampled] == [e.archive_id for e in pool]


def test_digest_sample_always_includes_best_and_own_parent_cluster(archive_env):
    store, archive, _ = archive_env
    _populate_multi_cluster_archive(store, archive)

    for slot in range(6):
        sampled = archive.digest_sample(1, slot, 2)
        signatures = {e.signature for e in sampled}
        assert archive.best().signature in signatures
        parent, _insp, _t, _k = archive.sample_parents(1, slot)
        assert parent.signature in signatures


def test_digest_sample_is_deterministic_given_same_seed(archive_env):
    store, archive, _ = archive_env
    _populate_multi_cluster_archive(store, archive)

    first = archive.digest_sample(2, 1, 3)
    second = archive.digest_sample(2, 1, 3)
    assert [e.archive_id for e in first] == [e.archive_id for e in second]


def test_digest_sample_varies_across_slots(archive_env):
    """Different slots should (generically) draw different subsamples -- otherwise per-slot
    digest sampling buys nothing over the shared full digest."""
    store, archive, _ = archive_env
    _populate_multi_cluster_archive(store, archive)

    samples = [tuple(e.archive_id for e in archive.digest_sample(3, slot, 3)) for slot in range(6)]
    assert len(set(samples)) > 1


def test_digest_sample_preserves_fitness_descending_order(archive_env):
    store, archive, _ = archive_env
    _populate_multi_cluster_archive(store, archive)

    sampled = archive.digest_sample(1, 0, 3)
    fitnesses = [e.fitness for e in sampled]
    assert fitnesses == sorted(fitnesses, reverse=True)


def test_digest_sample_k_zero_still_honors_inclusion_guarantees(archive_env):
    """k smaller than the required (best, parent) set doesn't drop the guaranteed entries -- the
    inclusion guarantee takes priority over the numeric target, see the method's own docstring."""
    store, archive, _ = archive_env
    _populate_multi_cluster_archive(store, archive)

    sampled = archive.digest_sample(1, 0, 0)
    signatures = {e.signature for e in sampled}
    assert archive.best().signature in signatures
    parent, _insp, _t, _k = archive.sample_parents(1, 0)
    assert parent.signature in signatures


def test_pauc_regression_tolerance_defaults_to_point_zero_five_and_round_trips(tmp_path):
    """Default gates a pAUC(q) regression beyond 0.05 (an unvalidated placeholder carried over
    from the legacy FPR tolerance's value -- see the field's own docstring) and survives a YAML
    round trip like every other SelectionConfig field."""
    from meridia.evolution.archive import load_selection_config

    assert SelectionConfig().pauc_regression_tolerance == 0.05

    path = tmp_path / "selection.yaml"
    path.write_text("pauc_regression_tolerance: 0.10\n")
    assert load_selection_config(path).pauc_regression_tolerance == 0.10


def test_grid_novelty_admits_a_candidate_colliding_with_baselines_cell(tmp_path):
    """Regression for a real bug found by /code-review: in `novelty_mode="grid"`, the archive's
    ONLY entry at insertion time is the baseline (seed_baseline already ran) -- a single-element
    pool's quantile bin edges put every pauc/recall_easy value in bin 0, so a genuinely novel
    candidate is guaranteed to land in baseline's own (pauc_bin, easy_recall_bin) cell. Before the
    fix, the grid-cell `existing` lookup included BASELINE_STATUS entries, baseline can never be
    `replace`d, and the candidate was silently discarded as a `cluster_member` -- never becoming
    its own archive entry. Grid-mode admission must be checked against ACTIVE_STATUS entries only;
    baseline stays fully sampleable, just excluded from this cell-collision check."""
    from meridia.evolution.fitness import partial_auc

    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])
    archive = Archive(
        store, "scope-grid", universe, SelectionConfig(novelty_mode="grid"), run_seed=42
    )
    archive.seed_baseline(baseline_rows, "run-1")
    assert len(archive.sampleable()) == 1  # baseline only

    cid = _insert_candidate(store, "x" * 100)
    rows = _rows({0, 1})
    outcome = archive.insert(
        cid,
        archive.score(rows),
        "x" * 100,
        "h",
        1,
        "run-1",
        pauc=partial_auc(rows, SelectionConfig().q),
    )
    assert outcome == "new_cluster"
    assert len(archive.sampleable()) == 2


# --- Phase 3 (docs/ROADMAP.md 3.1): approach_axis grid dimension --------------------------------


def test_grid_cell_separates_identical_pauc_recall_by_approach_axis(tmp_path):
    """The actual point of Phase 3's grid dimension: two candidates with IDENTICAL (pauc,
    recall_easy) -- so identical bin indices on every other axis -- must still land in DIFFERENT
    grid cells when their approach_axis differs, and so both get admitted as their own cluster
    rather than the second silently merging into the first's."""
    from meridia.evolution.fitness import partial_auc

    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])
    archive = Archive(
        store, "scope-axis-grid", universe, SelectionConfig(novelty_mode="grid"), run_seed=42
    )
    archive.seed_baseline(baseline_rows, "run-1")

    rows = _rows({0, 1})
    pauc = partial_auc(rows, SelectionConfig().q)

    cid_a = _insert_candidate(store, "a" * 100)
    outcome_a = archive.insert(
        cid_a, archive.score(rows), "a" * 100, "h", 1, "run-1", pauc=pauc, approach_axis="search"
    )
    assert outcome_a == "new_cluster"

    cid_b = _insert_candidate(store, "b" * 100)
    outcome_b = archive.insert(
        cid_b, archive.score(rows), "b" * 100, "h", 1, "run-1", pauc=pauc, approach_axis="veto"
    )
    # Without the axis dimension this would collide with candidate A's cell and be discarded as
    # a `cluster_member` -- with it, "search" and "veto" are different cells entirely.
    assert outcome_b == "new_cluster"
    assert len(archive.sampleable()) == 3  # baseline + both candidates, never merged


def test_grid_cell_same_axis_and_bins_still_collides(tmp_path):
    """Positive control for the above: two candidates with the SAME approach_axis (and identical
    pauc/recall_easy, hence identical bins) still land in the same cell -- the axis dimension adds
    separation, it doesn't turn off collision detection entirely."""
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])
    archive = Archive(
        store, "scope-axis-collide", universe, SelectionConfig(novelty_mode="grid"), run_seed=42
    )
    archive.seed_baseline(baseline_rows, "run-1")

    from meridia.evolution.fitness import partial_auc

    rows = _rows({0, 1})
    pauc = partial_auc(rows, SelectionConfig().q)

    cid_a = _insert_candidate(store, "c" * 100)
    archive.insert(
        cid_a, archive.score(rows), "c" * 100, "h", 1, "run-1", pauc=pauc, approach_axis="search"
    )
    cid_b = _insert_candidate(store, "d" * 200)
    outcome_b = archive.insert(
        cid_b, archive.score(rows), "d" * 200, "h", 1, "run-1", pauc=pauc, approach_axis="search"
    )
    assert outcome_b == "cluster_member"
    store.close()


def test_archive_entry_constructs_from_real_get_active_archive_row_with_approach_axis(tmp_path):
    """`ArchiveEntry(**row)` (Archive.__init__) must still construct from a real
    `store.get_active_archive` row now that its SELECT includes `c.approach_axis` -- this would
    raise `TypeError: unexpected keyword argument 'approach_axis'` if the dataclass field were
    missing."""
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])
    archive = Archive(store, "scope-row", universe, SelectionConfig(), run_seed=42)
    archive.seed_baseline(baseline_rows, "run-1")

    cid = store.insert_candidate(
        1, None, "h", "x" * 100, "stage3", run_id="run-1", approach_axis="search"
    )
    archive.insert(cid, archive.score(_rows({0, 1})), "x" * 100, "h", 1, "run-1")

    # Reload a fresh Archive instance purely from persisted store state (not the in-memory one
    # above) -- this is what actually exercises `ArchiveEntry(**row)` against the real column set.
    reloaded = Archive(store, "scope-row", universe, SelectionConfig(), run_seed=42)
    entries = {e.candidate_id: e for e in reloaded.entries}
    assert entries[cid].approach_axis == "search"
    store.close()


def test_legacy_row_with_null_approach_axis_normalizes_to_unspecified_and_grid_unchanged(tmp_path):
    """A legacy candidate row predating this column (approach_axis NULL in the DB, so None after
    the join) must fold to UNSPECIFIED_AXIS -- exactly today's (pre-Phase-3) grid behavior, not a
    crash or a distinct new bucket."""
    from meridia.llm.directions import UNSPECIFIED_AXIS

    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    baseline_rows = _rows(set())
    universe = item_universe_from_rows([baseline_rows])
    archive = Archive(
        store, "scope-legacy", universe, SelectionConfig(novelty_mode="grid"), run_seed=42
    )
    archive.seed_baseline(baseline_rows, "run-1")

    _insert_candidate(store, "legacy-source")  # no approach_axis passed -> None
    assert archive._approach_axis(None) == UNSPECIFIED_AXIS
    cell = archive._grid_cell(0.5, 0.5, None)
    assert cell[0] == UNSPECIFIED_AXIS
    store.close()


# --- Phase 5.5-F: sampleable()'s zero-region far_real tie-break --------------------------------


def _entry(archive_id, fitness, signature, far_real=None, status="active"):
    from meridia.evolution.archive import ArchiveEntry

    return ArchiveEntry(
        archive_id=archive_id,
        signature=signature,
        candidate_id=archive_id,
        fitness=fitness,
        threshold=1.0,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status=status,
        far_real=far_real,
    )


def _sampleable_of(entries):
    """Exercise Archive.sampleable()'s ordering directly on a hand-built entry list."""
    archive = Archive.__new__(Archive)
    archive.entries = entries
    return archive.sampleable()


def test_far_real_tiebreak_is_a_noop_when_fitnesses_differ():
    """The tie-break is a STRICT REFINEMENT: `far_real` is only consulted after `-fitness` ties,
    so wherever fitnesses differ the order must be byte-identical to the old (-fitness, signature)
    key -- including when the far_real ordering would have said the opposite."""
    entries = [
        _entry(1, fitness=0.5, signature="aa", far_real=0.9),  # worse far_real, better fitness
        _entry(2, fitness=0.3, signature="bb", far_real=0.0),
        _entry(3, fitness=0.9, signature="cc", far_real=1.0),
    ]
    got = [e.archive_id for e in _sampleable_of(entries)]
    old_key_order = [e.archive_id for e in sorted(entries, key=lambda e: (-e.fitness, e.signature))]
    assert got == old_key_order == [3, 1, 2]


def test_far_real_tiebreak_orders_the_zero_region_closest_to_passing_first():
    """Inside the zero region the penalty creates (every candidate at/above far_cap scores
    exactly 0.0), ties must be broken by how badly the candidate actually failed -- NOT by the
    signature hash, which is arbitrary with respect to quality."""
    entries = [
        _entry(1, fitness=0.0, signature="aaa", far_real=0.95),
        _entry(2, fitness=0.0, signature="zzz", far_real=0.55),  # closest to passing
        _entry(3, fitness=0.0, signature="mmm", far_real=0.75),
    ]
    assert [e.archive_id for e in _sampleable_of(entries)] == [2, 3, 1]
    # Under the OLD key this would have been signature order -- i.e. the worst one first.
    assert [e.archive_id for e in sorted(entries, key=lambda e: (-e.fitness, e.signature))] == [
        1,
        3,
        2,
    ]


def test_unmeasured_far_real_sorts_ahead_of_every_measured_value():
    """None (legacy rows, baseline/reference entries, real_far disabled) must not be treated as a
    failure. An unmeasured entry sorts as -1.0, ahead of even a perfect 0.0 -- absence of
    evidence is not evidence of a false-alarm problem."""
    entries = [
        _entry(1, fitness=0.4, signature="aaa", far_real=0.0),
        _entry(2, fitness=0.4, signature="bbb", far_real=None),
    ]
    assert [e.archive_id for e in _sampleable_of(entries)] == [2, 1]


def test_far_real_tiebreak_is_deterministic_and_total():
    """Equal fitness AND equal far_real still falls through to `signature`, so the order stays a
    total order and two runs cannot disagree."""
    entries = [
        _entry(1, fitness=0.0, signature="bbb", far_real=0.6),
        _entry(2, fitness=0.0, signature="aaa", far_real=0.6),
    ]
    assert [e.archive_id for e in _sampleable_of(entries)] == [2, 1]
    assert _sampleable_of(entries) == _sampleable_of(list(reversed(entries)))

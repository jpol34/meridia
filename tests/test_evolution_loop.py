from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.evaluation.controls import real_far_realization_seeds
from meridia.evaluation.promotion_gate import PromotionGateResult
from meridia.evolution import carry_over as carry_over_module
from meridia.evolution import loop as loop_module
from meridia.evolution.archive import SelectionConfig
from meridia.evolution.budgets import Budgets
from meridia.evolution.funnel import CandidateFunnelResult, FunnelConfig
from meridia.evolution.loop import run_evolution
from meridia.evolution.racing import RacingResult
from meridia.evolution.store import EvolutionStore
from meridia.llm.provider import LLMResponse

_PRICING = {"fake-model": {"input_usd_per_1k": 0.0, "output_usd_per_1k": 0.0}}

_CANNED_RESPONSE_TEXT = """
<hypothesis>
Try a different detrending window.
</hypothesis>

```python
from meridia.detectors.base import DetectionResult

class Dummy:
    name = "dummy"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0, metadata={},
        )

DETECTOR = Dummy()
```
"""


class FakeLLMProvider:
    """Each call returns source with a unique embedded call index, so tests exercising
    concurrency/promotion/lineage aren't accidentally short-circuited by duplicate-candidate
    detection (`Budgets.skip_duplicate_candidates`) -- that has its own dedicated tests using a
    provider that deliberately returns identical source every time."""

    model = "fake-model"

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def generate(self, system, messages):
        with self._lock:
            self.calls += 1
            n = self.calls
        # The unique marker must be INSIDE the fenced code block (extract_hypothesis_and_code
        # only captures what's between the fences), or source_code would be identical every call.
        text = _CANNED_RESPONSE_TEXT.replace("class Dummy:", f"# call {n}\nclass Dummy:")
        return LLMResponse(text=text, input_tokens=10, output_tokens=10, model=self.model)


class AlwaysUnparseableLLMProvider:
    model = "fake-model"

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def generate(self, system, messages):
        with self._lock:
            self.calls += 1
        return LLMResponse(
            text="not the expected format at all",
            input_tokens=10,
            output_tokens=10,
            model=self.model,
        )


_FORBIDDEN_RESPONSE_TEXT = """
<hypothesis>
Try a dynamic-import based approach.
</hypothesis>

```python
from meridia.detectors.base import DetectionResult

class Dummy:
    name = "dummy"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        mod = __import__("time")
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0, metadata={},
        )

DETECTOR = Dummy()
```
"""


class _ForbiddenThenCleanLLMProvider:
    """First response parses but fails validate_candidate_source (a live __import__ call, not
    dead code -- irrelevant to the static check, which flags it either way); second response is
    clean. Models a candidate that successfully self-repairs a static-safety violation."""

    model = "fake-model"

    def __init__(self):
        self.calls = 0
        self.received_messages = []
        self._lock = threading.Lock()

    def generate(self, system, messages):
        with self._lock:
            self.calls += 1
            n = self.calls
        self.received_messages.append(list(messages))
        text = _FORBIDDEN_RESPONSE_TEXT if n == 1 else _CANNED_RESPONSE_TEXT
        return LLMResponse(text=text, input_tokens=10, output_tokens=10, model=self.model)


class _AlwaysForbiddenLLMProvider:
    """Every response parses but always fails validate_candidate_source -- models a candidate
    whose static-safety violation survives every repair attempt."""

    model = "fake-model"

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def generate(self, system, messages):
        with self._lock:
            self.calls += 1
        return LLMResponse(
            text=_FORBIDDEN_RESPONSE_TEXT, input_tokens=10, output_tokens=10, model=self.model
        )


class _MessageRecordingLLMProvider:
    """Always unparseable, but records every `messages` argument it receives so repair-retry
    tests can assert the conversation is built incrementally (multi-turn), not reconstructed as a
    single-turn prompt each attempt."""

    model = "fake-model"

    def __init__(self):
        self.calls = 0
        self.received_messages = []
        self._lock = threading.Lock()

    def generate(self, system, messages):
        with self._lock:
            self.calls += 1
        self.received_messages.append(list(messages))
        return LLMResponse(
            text="not the expected format at all",
            input_tokens=10,
            output_tokens=10,
            model=self.model,
        )


def _make_ctx(
    *,
    best_entry,
    digest="",
    budget_summary="$0.0000 spent of $0.00 total; 0/0 calls used this generation",
    show_pauc_and_tau=False,
    selection_q=0.10,
):
    from meridia.llm.prompt_config import PromptingConfig

    return loop_module._GenerationPromptContext(
        digest=digest,
        best_entry=best_entry,
        budget_summary=budget_summary,
        prompting=PromptingConfig(show_pauc_and_tau=show_pauc_and_tau),
        selection_q=selection_q,
    )


def _manifest():
    entries = [
        DatasetStarEntry(
            tic_id=f"d{i}", sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
        )
        for i in range(3)
    ] + [
        DatasetStarEntry(
            tic_id=f"v{i}", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        )
        for i in range(2)
    ]
    return DatasetManifest(
        dataset_name="test",
        config_path="c.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )


def _fake_baseline_combined_df() -> pd.DataFrame:
    """A controlled baseline result (weak/moderate always not_recovered -> recall_score=0.0)
    so promotion tests don't depend on real BLS behavior against synthetic curves (which, per
    Milestone 1's own finding, can trivially recover even the weak case on a clean curve)."""
    rows = []
    for split in ("dev", "validation"):
        for tic in (f"{split[0]}0", f"{split[0]}1"):
            for case, true_period in (
                ("easy", 3.5),
                ("moderate", 3.5),
                ("weak", 3.5),
                ("control", None),
            ):
                rows.append(
                    {
                        "tic_id": tic,
                        "sector": 1,
                        "split": split,
                        "case": case,
                        "injected_rp_rs": 0.1,
                        "true_period_days": true_period,
                        "recovered_period_days": None,
                        "status": "not_recovered" if true_period else None,
                        "top_score": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def _patch_baseline(monkeypatch, call_counter: dict | None = None):
    """loop.py now calls run_baseline_benchmark once for the dev split and once per stage3 seed
    for the validation split (see run_evolution's gen-0 baseline seeding) -- the fake must
    actually respect `splits`, unlike before when loop.py filtered the combined_df itself.
    `call_counter`, if given, is incremented once per call -- used by baseline-cache tests to
    confirm a cache hit skips this call entirely."""

    def fake_run_baseline_benchmark(
        manifest, cache_dir, detector, seed, splits=(SplitName.DEV, SplitName.VALIDATION), **kw
    ):
        if call_counter is not None:
            call_counter["n"] += 1
        df = _fake_baseline_combined_df()
        split_values = {s.value for s in splits}
        return df[df["split"].isin(split_values)].reset_index(drop=True), []

    def fake_baseline_control_rows(
        manifest,
        cache_dir,
        detector,
        seed,
        n_realizations,
        star_cache,
        split=SplitName.VALIDATION,
        pool=None,  # P3-1: real callers now pass the stage3 ProcessPoolExecutor (or None)
    ):
        # Realization-protocol control rows for the fake baseline: distinct scores per
        # realization (what the real _baseline_control_rows produces via block scrambling),
        # low enough that recovered candidate scores clear the resulting tau.
        return [
            {
                "tic_id": tic,
                "seed": seed + 500_000 * i,
                "case": "control",
                "injected_rp_rs": None,
                "true_period_days": None,
                "recovered_period_days": None,
                "status": None,
                "top_score": 1.0 + 0.1 * i,
            }
            for tic in ("v0", "v1")
            for i in range(max(1, n_realizations))
        ]

    monkeypatch.setattr(loop_module, "run_baseline_benchmark", fake_run_baseline_benchmark)
    monkeypatch.setattr(loop_module, "_baseline_control_rows", fake_baseline_control_rows)


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


class _FakeReferenceDetector:
    """`detect()` deliberately raises -- with `_patch_baseline` in effect, run_baseline_benchmark
    and _baseline_control_rows are both faked, so detect() is never actually called on this
    fixture's path. If a future change makes it reachable, the resulting AssertionError is a
    clearer failure than a silent behavior change."""

    name = "fake-reference"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        raise AssertionError("detect() should not be called -- run_baseline_benchmark is patched")


def test_ensure_reference_rows_refactor_byte_identical_report(store, tmp_path, monkeypatch):
    """Pins `run_reference_benchmark`'s `ReferenceBenchmarkReport` output (and the reference_cache
    row it writes) on a fixed fixture BEFORE the `ensure_reference_rows` extraction (loop.py's
    former inline block at 1616-1631) lands as its own commit -- this test must pass unmodified
    both before and after that commit, proving the refactor is behavior-preserving."""
    _patch_baseline(monkeypatch)
    manifest = _manifest()
    cache_dir = tmp_path / "cache"
    funnel_config = FunnelConfig(
        real_far_enabled=False, stage3_injection_seeds=1, stage3_control_seeds=1
    )
    selection_config = SelectionConfig()
    detector = _FakeReferenceDetector()

    report = loop_module.run_reference_benchmark(
        detector,
        "DETECTOR = None",
        "a fixed reference hypothesis",
        store,
        manifest,
        cache_dir,
        seed=1,
        funnel_config=funnel_config,
        selection_config=selection_config,
        max_workers=1,
    )

    assert report.detector_name == "fake-reference"
    assert report.already_present is False
    assert report.archive_outcome is not None
    assert report.q == selection_config.q
    assert report.fitness_reference is not None
    assert report.fitness_baseline is not None
    assert report.threshold_reference is not None
    assert report.bootstrap is not None

    # The cache row this run wrote must be addressable under exactly the key
    # ensure_reference_rows is required to reproduce post-refactor.
    manifest_hash = loop_module._hash_manifest(manifest)
    funnel_config_hash = loop_module._hash_funnel_config(funnel_config)
    params_hash = hashlib.sha256(repr(sorted(vars(detector).items())).encode("utf-8")).hexdigest()
    ref_cache_key = (
        f"{manifest_hash}:1:{funnel_config_hash}:{detector.name}:{detector.version}:{params_hash}"
    )
    cached_rows = store.get_cached_reference_rows(ref_cache_key)
    assert cached_rows is not None
    assert len(cached_rows) > 0

    # A second call with byte-identical detector source must be idempotent (no new archive
    # insertion) and must return the SAME cached rows rather than recomputing.
    report2 = loop_module.run_reference_benchmark(
        detector,
        "DETECTOR = None",
        "a fixed reference hypothesis",
        store,
        manifest,
        cache_dir,
        seed=1,
        funnel_config=funnel_config,
        selection_config=selection_config,
        max_workers=1,
    )
    assert report2.already_present is True
    assert report2.archive_outcome is None
    assert report2.fitness_reference == report.fitness_reference
    assert report2.threshold_reference == report.threshold_reference


def _tls_correlation_test_inputs(tmp_path):
    """Shared setup for ensure_tls_correlation_check tests: the same manifest/funnel-config shape
    as test_ensure_reference_rows_refactor_byte_identical_report above, reused rather than
    reinvented (real_far disabled and small seed counts to keep the fake-baseline fan-out tiny)."""
    manifest = _manifest()
    cache_dir = tmp_path / "cache"
    funnel_config = FunnelConfig(
        real_far_enabled=False, stage3_injection_seeds=1, stage3_control_seeds=1
    )
    selection_config = SelectionConfig()
    return manifest, cache_dir, funnel_config, selection_config


def test_ensure_tls_correlation_check_cache_miss_computes_and_persists(
    store, tmp_path, monkeypatch
):
    """Cache-miss path against the fixture manifest test_ensure_reference_rows_refactor_... uses:
    ensure_tls_correlation_check must compute both row sets, persist a tls_correlation_checks row,
    and return usable stats -- and must not touch the archive/candidates tables at all."""
    from meridia.evolution.loop import ensure_tls_correlation_check
    from meridia.evolution.tls_correlation import TlsCorrelationStats

    _patch_baseline(monkeypatch)
    manifest, cache_dir, funnel_config, selection_config = _tls_correlation_test_inputs(tmp_path)

    stats = ensure_tls_correlation_check(
        store,
        manifest,
        cache_dir,
        seed=1,
        funnel_config=funnel_config,
        star_cache=loop_module._PreparedStarCache(),
        selection_config=selection_config,
        run_id=None,
        max_workers=1,
    )

    assert isinstance(stats, TlsCorrelationStats)
    assert stats.n_items > 0

    manifest_hash = loop_module._hash_manifest(manifest)
    funnel_config_hash = loop_module._hash_funnel_config(funnel_config)
    scope_key = f"{manifest_hash}:{funnel_config_hash}:1"
    persisted = store.get_latest_tls_correlation_check(scope_key)
    assert persisted is not None
    assert persisted["n_items"] == stats.n_items
    assert persisted["kendall_tau"] == stats.kendall_tau

    # No archive/candidates side effects: the diagnostic must never seed a baseline cluster or
    # insert a candidate/archive row.
    with store._lock:
        archive_count = store._conn.execute("SELECT COUNT(*) AS n FROM archive").fetchone()["n"]
        candidates_count = store._conn.execute("SELECT COUNT(*) AS n FROM candidates").fetchone()[
            "n"
        ]
    assert archive_count == 0
    assert candidates_count == 0


def test_ensure_tls_correlation_check_cache_hit_skips_recompute(store, tmp_path, monkeypatch):
    """Once both the BLS baseline cache and the TLS reference cache are warm, a second call must
    not recompute either row set -- run_baseline_benchmark (the fake stand-in for the expensive
    per-star benchmark) is called exactly as many times as the first (cold) call needed, never
    again on the second (warm) call."""
    from meridia.evolution.loop import ensure_tls_correlation_check

    call_counter = {"n": 0}
    _patch_baseline(monkeypatch, call_counter=call_counter)
    manifest, cache_dir, funnel_config, selection_config = _tls_correlation_test_inputs(tmp_path)

    ensure_tls_correlation_check(
        store,
        manifest,
        cache_dir,
        seed=1,
        funnel_config=funnel_config,
        star_cache=loop_module._PreparedStarCache(),
        selection_config=selection_config,
        max_workers=1,
    )
    calls_after_first = call_counter["n"]
    assert calls_after_first > 0

    ensure_tls_correlation_check(
        store,
        manifest,
        cache_dir,
        seed=1,
        funnel_config=funnel_config,
        star_cache=loop_module._PreparedStarCache(),
        selection_config=selection_config,
        max_workers=1,
    )
    assert call_counter["n"] == calls_after_first


def _passing_funnel_result(
    score: float, all_recovered: bool | None = None, n_recovered: int | None = None
) -> CandidateFunnelResult:
    """Fake stage3 result whose FITNESS tracks `score`: of the 8 (tic v0/v1, seed 1/1001, case
    weak/moderate) injected items, round(score*8) are recovered (unless `n_recovered` overrides
    the count, or `all_recovered` forces all/none) -- so under the archive's F(q) selection,
    higher `score` means genuinely better thresholded behavior, distinct signatures, and a real
    paired-bootstrap delta against the fake baseline (which recovers nothing). Control rows use
    the same realization seeds as the fake baseline with scores below every recovered item's
    score, so tau never blocks a recovered item. Keys match what run_evolution derives for this
    test file's manifest/seed=1/default stage3_injection_seeds=2."""
    if all_recovered is not None:
        n_rec = 8 if all_recovered else 0
    elif n_recovered is not None:
        n_rec = n_recovered
    else:
        n_rec = round(score * 8)

    # Star-interleaved enumeration: recovered items spread evenly across v0/v1, because the
    # star-level bootstrap (correctly) cannot call an improvement concentrated on a single one
    # of two stars significant -- a recovery pattern like that would make every promotion test
    # fail for the right statistical reason and the wrong test reason.
    items = [
        (tic, sd, case) for sd in (1, 1001) for case in ("weak", "moderate") for tic in ("v0", "v1")
    ]
    stage3_raw_rows = (
        [
            {
                "tic_id": tic,
                "seed": sd,
                "case": case,
                "status": "exact" if i < n_rec else "not_recovered",
                "true_period_days": 3.5,
                "top_score": 50.0 if i < n_rec else 3.0,
            }
            for i, (tic, sd, case) in enumerate(items)
        ]
        + [
            {
                "tic_id": tic,
                "seed": 1 + 500_000 * i,
                "case": "control",
                "injected_rp_rs": None,
                "true_period_days": None,
                "recovered_period_days": None,
                "status": None,
                "top_score": 1.0 + 0.1 * i,
            }
            for tic in ("v0", "v1")
            for i in range(8)
        ]
        + _fake_real_far_rows(1)
    )
    return CandidateFunnelResult(
        stage_reached="stage3",
        passed=True,
        recall_by_case={
            "stage2": [{"case": "weak", "n": 3, "recall": score, "exact_recall": score}],
            "stage3": [{"case": "weak", "n": 2, "recall": score, "exact_recall": score}],
        },
        recall_score=score,
        error=None,
        runtime_exceeded=False,
        static_violations=[],
        stage3_raw_rows=stage3_raw_rows,
    )


def _fake_real_far_rows(seed: int = 1, top_score: float = 0.1) -> list[dict]:
    """Phase 5.5-F: the real_far rows a post-5.5-F funnel always produces at stage3.

    These fake funnel results must include them or every candidate scores `fitness = None`:
    with the axis enabled, "no real_far rows" means the sub-stage never completed, which is
    deliberately undefined rather than silently unpenalized (see fitness.py::fitness).

    `top_score=0.1` sits below these fixtures' control scores (1.0+), so `far_real == 0.0` and
    `far_penalty == 1.0` -- i.e. these rows are present and measured but apply NO penalty,
    keeping every pre-existing assertion about fitness VALUES unchanged."""
    return [
        {
            "tic_id": tic,
            "seed": realization_seed,
            "case": "real_far",
            "injected_rp_rs": None,
            "true_period_days": None,
            "recovered_period_days": None,
            "status": None,
            "top_score": top_score,
        }
        for tic in ("d0", "d1")
        for realization_seed in real_far_realization_seeds(seed)
    ]


def _passing_funnel_result_for_seed(score: float, seed: int) -> CandidateFunnelResult:
    """Like `_passing_funnel_result`, but with the injection/control realization seeds derived
    from the given ambient `seed` (`seed`, `seed + 1000` for weak/moderate; `seed + 500_000*i` for
    control) instead of hardcoded to 1/1001 -- needed so a fake candidate's stage3_raw_rows land
    on the SAME item universe `run_evolution` itself derives for that seed (funnel.py's real
    `seed + 1000*i`/`_baseline_control_rows` convention), not always seed=1's universe regardless
    of which seed the test is actually exercising."""
    n_rec = round(score * 8)
    items = [
        (tic, sd, case)
        for sd in (seed, seed + 1000)
        for case in ("weak", "moderate")
        for tic in ("v0", "v1")
    ]
    stage3_raw_rows = (
        [
            {
                "tic_id": tic,
                "seed": sd,
                "case": case,
                "status": "exact" if i < n_rec else "not_recovered",
                "true_period_days": 3.5,
                "top_score": 50.0 if i < n_rec else 3.0,
            }
            for i, (tic, sd, case) in enumerate(items)
        ]
        + [
            {
                "tic_id": tic,
                "seed": seed + 500_000 * i,
                "case": "control",
                "injected_rp_rs": None,
                "true_period_days": None,
                "recovered_period_days": None,
                "status": None,
                "top_score": 1.0 + 0.1 * i,
            }
            for tic in ("v0", "v1")
            for i in range(8)
        ]
        + _fake_real_far_rows(seed)
    )
    return CandidateFunnelResult(
        stage_reached="stage3",
        passed=True,
        recall_by_case={
            "stage2": [{"case": "weak", "n": 3, "recall": score, "exact_recall": score}],
            "stage3": [{"case": "weak", "n": 2, "recall": score, "exact_recall": score}],
        },
        recall_score=score,
        error=None,
        runtime_exceeded=False,
        static_violations=[],
        stage3_raw_rows=stage3_raw_rows,
    )


def test_population_runs_concurrently_and_picks_correct_best_regardless_of_completion_order(
    monkeypatch, store
):
    """Concurrency correctness test: `population` candidates run via a thread pool and can
    complete in any order. Deliberately makes the best-scoring candidate finish LAST (longest
    sleep) to confirm champion selection picks the true best by score, not by arrival order --
    and that all 5 candidates actually get evaluated and persisted despite running concurrently."""
    _patch_baseline(monkeypatch)

    call_index = {"n": 0}
    call_lock = threading.Lock()
    scores = [0.1, 0.2, 0.3, 0.99, 0.4]  # index 3 (score 0.99) is the true best

    def fake_run_funnel(
        source_code, manifest, cache_dir, seed, funnel_config, max_runtime, champion_dev_score, **kw
    ):
        with call_lock:
            idx = call_index["n"]
            call_index["n"] += 1
        score = scores[idx % len(scores)]
        time.sleep(0.15 if score >= 0.99 else 0.02)  # best-scoring candidate finishes last
        return _passing_funnel_result(score)

    monkeypatch.setattr(loop_module, "run_funnel", fake_run_funnel)

    provider = FakeLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=100, max_external_spend_usd=1000.0, max_concurrent_candidates=5
    )
    funnel_config = FunnelConfig(min_champion_margin=0.0625)

    summary = run_evolution(
        generations=1,
        population=5,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )

    assert summary.champion_history[1].candidates_tried == 5
    assert summary.final_champion_recall_score == pytest.approx(0.99)
    assert provider.calls == 5


def test_on_progress_failure_does_not_abort_the_run(monkeypatch, store):
    """A real incident on Railway: `on_progress` (worker threads, via `_log`) hit a transient
    stdout write failure and the exception propagated through the future, aborting the whole run
    after a single candidate. Progress logging is best-effort -- a write failure must never cost
    the rest of the run, same non-fatal philosophy as the periodic state-snapshot upload."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))

    def flaky_on_progress(msg):
        raise ValueError("I/O operation on closed file.")

    provider = FakeLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=100, max_external_spend_usd=1000.0, max_concurrent_candidates=3
    )
    funnel_config = FunnelConfig(min_champion_margin=0.0625)

    summary = run_evolution(
        generations=1,
        population=3,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        on_progress=flaky_on_progress,
    )

    assert summary.champion_history[1].candidates_tried == 3
    assert provider.calls == 3


def test_baseline_workers_reaches_the_baseline_benchmark_process_pool(monkeypatch, store):
    """Regression for a real bug found live on Railway (2026-09-08): `cli/main.py`'s `evolve`
    command never exposed a `--workers` flag at all, so `ensure_baseline_rows` silently defaulted
    to `max_workers=1` -- every `evolve` run's one-time BLS baseline pass ran fully serial across
    the whole manifest regardless of available cores, even on a 32-vCPU Railway box tuned
    everywhere else for real parallelism. Asserts `run_evolution`'s new `baseline_workers` param
    actually reaches `run_baseline_benchmark`'s `max_workers` kwarg, not just that it's accepted
    and silently dropped somewhere in the call chain."""
    captured_max_workers: list[int | None] = []

    def fake_run_baseline_benchmark(
        manifest, cache_dir, detector, seed, splits=(SplitName.DEV, SplitName.VALIDATION), **kw
    ):
        captured_max_workers.append(kw.get("max_workers"))
        df = _fake_baseline_combined_df()
        split_values = {s.value for s in splits}
        return df[df["split"].isin(split_values)].reset_index(drop=True), []

    def fake_baseline_control_rows(
        manifest,
        cache_dir,
        detector,
        seed,
        n_realizations,
        star_cache,
        split=SplitName.VALIDATION,
        pool=None,  # P3-1: real callers now pass the stage3 ProcessPoolExecutor (or None)
    ):
        return [
            {
                "tic_id": tic,
                "seed": seed + 500_000 * i,
                "case": "control",
                "injected_rp_rs": None,
                "true_period_days": None,
                "recovered_period_days": None,
                "status": None,
                "top_score": 1.0 + 0.1 * i,
            }
            for tic in ("v0", "v1")
            for i in range(max(1, n_realizations))
        ]

    monkeypatch.setattr(loop_module, "run_baseline_benchmark", fake_run_baseline_benchmark)
    monkeypatch.setattr(loop_module, "_baseline_control_rows", fake_baseline_control_rows)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))

    provider = FakeLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=100, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )
    funnel_config = FunnelConfig(min_champion_margin=0.0625)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        baseline_workers_override=17,
    )

    assert captured_max_workers, "run_baseline_benchmark was never called"
    assert all(w == 17 for w in captured_max_workers)


def test_omitted_baseline_workers_falls_through_to_the_resolved_default(monkeypatch, store):
    """Companion to the test above, for the other half of the 2026-09-08 fix: `evolve --workers`
    used to default to `os.cpu_count() or 4`, so this parameter was ALWAYS set and the
    auto-detection path in `concurrency.py::resolve_concurrency` could never fire for the baseline
    pass. With the override omitted, the resolved value must reach the pool instead --
    `os.cpu_count() or 4` under the default `cpu_scaling.mode: fixed` (found live on Railway,
    2026-09-10: an earlier version of this fallback was a literal `1`, which silently regressed
    the baseline pass to serial for any caller relying on the omitted-flag default -- exactly what
    `run_evolve_job.sh` became once it stopped hardcoding `--workers 32`). `os.cpu_count() or 4`
    is what actually reproduces "no behavior change for any caller that never passed the flag",
    since that was `evolve --workers`'s own bare default before this module existed."""
    captured_max_workers: list[int | None] = []

    def fake_run_baseline_benchmark(
        manifest, cache_dir, detector, seed, splits=(SplitName.DEV, SplitName.VALIDATION), **kw
    ):
        captured_max_workers.append(kw.get("max_workers"))
        df = _fake_baseline_combined_df()
        split_values = {s.value for s in splits}
        return df[df["split"].isin(split_values)].reset_index(drop=True), []

    def fake_baseline_control_rows(
        manifest, cache_dir, detector, seed, n_realizations, star_cache, split=None, pool=None
    ):
        return [
            {
                "tic_id": tic,
                "seed": seed + 500_000 * i,
                "case": "control",
                "injected_rp_rs": None,
                "true_period_days": None,
                "recovered_period_days": None,
                "status": None,
                "top_score": 1.0 + 0.1 * i,
            }
            for tic in ("v0", "v1")
            for i in range(max(1, n_realizations))
        ]

    monkeypatch.setattr(loop_module, "run_baseline_benchmark", fake_run_baseline_benchmark)
    monkeypatch.setattr(loop_module, "_baseline_control_rows", fake_baseline_control_rows)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=Budgets(
            max_llm_calls_per_generation=100,
            max_external_spend_usd=1000.0,
            max_concurrent_candidates=1,
        ),
        funnel_config=FunnelConfig(min_champion_margin=0.0625),
        pricing=_PRICING,
    )

    assert captured_max_workers, "run_baseline_benchmark was never called"
    expected = os.cpu_count() or 4
    assert all(w == expected for w in captured_max_workers)


class _OneSlotRaisesLLMProvider:
    """Raises on exactly one call (modeling a live incident: an Anthropic API call that exhausted
    the SDK's own max_retries=6 and finally raised anthropic.APITimeoutError), succeeds on every
    other call. Not model-specific -- any exception escaping generate() must be handled the same
    way by the caller."""

    model = "fake-model"

    def __init__(self, fail_on_call: int):
        self.calls = 0
        self.fail_on_call = fail_on_call
        self._lock = threading.Lock()

    def generate(self, system, messages):
        with self._lock:
            self.calls += 1
            n = self.calls
        if n == self.fail_on_call:
            raise TimeoutError("simulated exhausted-retry API timeout")
        text = _CANNED_RESPONSE_TEXT.replace("class Dummy:", f"# call {n}\nclass Dummy:")
        return LLMResponse(text=text, input_tokens=10, output_tokens=10, model=self.model)


def test_one_slots_llm_call_failure_does_not_abort_the_run(monkeypatch, store):
    """A real incident on Railway (Phase 1 arm-B A/B gate, 2026-09-07): a single candidate slot's
    Anthropic API call raised APITimeoutError after exhausting the SDK's own 6 retries, and that
    exception propagated out of the ThreadPoolExecutor future's `.result()`, crashing the entire
    `evolve` process mid-generation and discarding every other slot's already-computed result --
    requiring a manual `--resume` to recover. One slot's exhausted-retry failure must not sacrifice
    the rest of the generation or the run: it's treated as a no-candidate result for that slot
    only, and the run continues."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))

    provider = _OneSlotRaisesLLMProvider(fail_on_call=2)
    budgets = Budgets(
        max_llm_calls_per_generation=100, max_external_spend_usd=1000.0, max_concurrent_candidates=4
    )
    funnel_config = FunnelConfig(min_champion_margin=0.0625)

    summary = run_evolution(
        generations=2,
        population=4,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )

    # The run must complete both requested generations, not abort after the first.
    assert summary.generations_run == 2
    assert summary.stop_reason is None
    # Generation 1 had one slot fail (candidate_id=None, silently dropped) -- 3 of 4 succeeded.
    assert summary.champion_history[1].candidates_tried == 3
    # Generation 2 is unaffected (fail_on_call=2 only ever fires once).
    assert summary.champion_history[2].candidates_tried == 4


def test_scope_key_changes_with_stage3_injection_seeds():
    """`_hash_funnel_config`'s own docstring says stage3_injection_seeds `must` be included --
    it's load-bearing for archive/baseline-cache correctness (results under different seed counts
    aren't comparable), but had no direct test. Use model_copy so this is immune to the
    FunnelConfig pydantic default, which is intentionally left at 2 for other tests."""
    manifest = _manifest()
    base = FunnelConfig(min_champion_margin=0.0625, stage3_injection_seeds=4)
    widened = base.model_copy(update={"stage3_injection_seeds": 8})

    assert loop_module.scope_key_for(manifest, base, seed=1) != loop_module.scope_key_for(
        manifest, widened, seed=1
    )
    assert loop_module.scope_key_for(manifest, base, seed=1) == loop_module.scope_key_for(
        manifest, base.model_copy(), seed=1
    )


def test_scope_key_changes_with_timeout_scaling_config():
    """Deliberately the OPPOSITE test from PropertyCheckConfig's scope-key EXCLUSION test
    (test_property_check_config_does_not_affect_scope_key): timeout_scaling is a NESTED
    FunnelConfig field, not a sibling config excluded from _hash_funnel_config, because it changes
    which items get killed and therefore feeds F(q)/pauc/promotion directly -- an adversarial plan
    review caught that excluding it (the PropertyCheckConfig pattern) would let dial-on and
    dial-off runs share one archive scope and mix stage3 rows scored under two different timeout
    regimes into one promotion history. This test pins the field IN the hash, not out of it."""
    from meridia.evolution.timeout_scaling import TimeoutScalingConfig

    manifest = _manifest()
    base = FunnelConfig(min_champion_margin=0.0625)
    scaled = base.model_copy(
        update={"timeout_scaling": TimeoutScalingConfig(enabled=True, max_timeout_seconds=150.0)}
    )

    assert loop_module.scope_key_for(manifest, base, seed=1) != loop_module.scope_key_for(
        manifest, scaled, seed=1
    )
    assert loop_module.scope_key_for(manifest, base, seed=1) == loop_module.scope_key_for(
        manifest, base.model_copy(), seed=1
    )


def test_stage0_rejection_reason_is_persisted(monkeypatch, store):
    """Regression test: a live run once left stage0-rejected candidates with no queryable
    record of *why* (recall_by_case is empty, so the metrics-insertion loop never ran) --
    diagnosing a systemic prompt/allowlist bug required manually re-running
    validate_candidate_source against stored source. loop.py must persist the reason even when
    there are no per-case records."""
    _patch_baseline(monkeypatch)
    rejection = CandidateFunnelResult(
        stage_reached="stage0",
        passed=False,
        recall_by_case={},
        recall_score=None,
        error="forbidden import: time",
        runtime_exceeded=False,
        static_violations=["forbidden import: time"],
    )
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: rejection)

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    row = store._conn.execute(
        "SELECT stage, error FROM candidate_metrics ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row is not None
    assert row["stage"] == "stage0"
    assert row["error"] == "forbidden import: time"


def test_later_stage_crash_reason_is_persisted_even_when_earlier_stage_succeeded(
    monkeypatch, store
):
    """Regression test: a live run had stage2 succeed (producing real records, so
    recall_by_case is non-empty) and then stage3 crash -- the earlier stage0-only fix
    (`if not funnel_result.recall_by_case`) didn't catch this, since the dict wasn't empty, just
    missing the *failing* stage's own key. Stage3's crash reason was silently dropped, and the
    logged recall_score was actually just the carried-over stage2 score, misleadingly labeled as
    a stage3 result."""
    _patch_baseline(monkeypatch)
    partial_failure = CandidateFunnelResult(
        stage_reached="stage3",
        passed=False,
        recall_by_case={"stage2": [{"case": "weak", "n": 3, "recall": 0.5, "exact_recall": 0.5}]},
        recall_score=0.5,
        error="crashed on stage3 validation benchmark: v1/weak: SandboxViolation: blocked call",
        runtime_exceeded=False,
        static_violations=[],
    )
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: partial_failure)

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    rows = store._conn.execute("SELECT stage, error FROM candidate_metrics ORDER BY id").fetchall()
    stages = {r["stage"]: r["error"] for r in rows}
    assert stages.get("stage2") is None  # stage2 itself succeeded, no error
    assert "stage3" in stages
    assert "SandboxViolation" in stages["stage3"]


def test_stage3_raw_rows_persisted_even_when_stage3_crashes(monkeypatch, store):
    """Regression test: a stage3 crash/timeout can still carry real (partial) stage3_raw_rows --
    e.g. a crash-tolerant rejection after some evaluations already ran. stage3_raw_rows must be
    persisted from THIS path too, not just the "stage completed normally" path, or pAUC data would
    be silently missing for every stage3-rejected candidate (this is exactly what a live
    verification run surfaced: both candidates were rejected_at_stage3 and control_rows came back
    NULL before this fix)."""
    _patch_baseline(monkeypatch)
    partial_failure = CandidateFunnelResult(
        stage_reached="stage3",
        passed=False,
        recall_by_case={"stage2": [{"case": "weak", "n": 3, "recall": 0.5, "exact_recall": 0.5}]},
        recall_score=0.5,
        error="crash rate 5/10 exceeded max_crash_fraction",
        runtime_exceeded=False,
        static_violations=[],
        stage3_raw_rows=[
            {
                "tic_id": "v0",
                "seed": 1,
                "case": "control",
                "true_period_days": None,
                "top_score": 3.2,
            },
            {
                "tic_id": "v0",
                "seed": 1,
                "case": "weak",
                "true_period_days": 3.0,
                "status": "not_recovered",
                "top_score": None,
            },
        ],
    )
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: partial_failure)

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    row = store._conn.execute(
        "SELECT stage3_raw_rows FROM candidate_metrics WHERE stage = 'stage3' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["stage3_raw_rows"] is not None
    import json

    stage3_raw_rows = json.loads(row["stage3_raw_rows"])
    assert (
        len(stage3_raw_rows) == 2
    )  # full multi-case set (1 control + 1 weak), not control-filtered
    control_row = next(r for r in stage3_raw_rows if r["case"] == "control")
    assert control_row["top_score"] == pytest.approx(3.2)


def test_llm_max_repair_attempts_is_a_tunable_dial(monkeypatch, store):
    """A live run found a single hardcoded repair retry still left some candidates unparseable.
    `llm_max_repair_attempts` (configs/budgets.yaml) now controls how many extra attempts are
    made -- confirm the LLM call count actually tracks the configured value (1 initial + N
    repairs), for both a low and a higher setting, with a single population=1 candidate that
    never parses."""
    _patch_baseline(monkeypatch)
    provider = AlwaysUnparseableLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, llm_max_repair_attempts=3
    )

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert provider.calls == 1 + 3


def test_unparseable_response_persists_raw_text_for_diagnosis(monkeypatch, store):
    """Regression test: llm_invalid_output candidates previously left no trace of what the LLM
    actually returned (hypothesis/source_code both NULL), making a live run's repeated parse
    failures undiagnosable without re-running. The raw text of the LAST attempt (the
    most-repaired one) must now be persisted."""
    _patch_baseline(monkeypatch)
    provider = AlwaysUnparseableLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, llm_max_repair_attempts=1
    )

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    row = store._conn.execute(
        "SELECT status, raw_response_text FROM candidates ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["status"] == "llm_invalid_output"
    assert row["raw_response_text"] == "not the expected format at all"


def test_repair_retries_continue_the_conversation_instead_of_resending_the_prompt(
    monkeypatch, store
):
    """A repair retry should extend the same conversation (original prompt, the model's own
    malformed reply, then a short reformat instruction) rather than resending a reconstructed
    whole prompt as a fresh single-turn message."""
    _patch_baseline(monkeypatch)
    provider = _MessageRecordingLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, llm_max_repair_attempts=1
    )

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert len(provider.received_messages) == 2
    first_call_messages = provider.received_messages[0]
    second_call_messages = provider.received_messages[1]
    assert len(first_call_messages) == 1
    assert first_call_messages[0]["role"] == "user"

    assert len(second_call_messages) == 3
    assert second_call_messages[0] == first_call_messages[0]
    assert second_call_messages[1]["role"] == "assistant"
    assert second_call_messages[1]["content"] == "not the expected format at all"
    assert second_call_messages[2]["role"] == "user"
    assert "could not be parsed" in second_call_messages[2]["content"]


def test_stage0_violation_repairs_successfully_on_retry(monkeypatch, store):
    """A candidate whose first response fails validate_candidate_source (forbidden __import__
    call) should get a repair message naming the violation and, if its next attempt is clean,
    proceed to the normal funnel path instead of being rejected outright."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))

    provider = _ForbiddenThenCleanLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, llm_max_repair_attempts=1
    )

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert provider.calls == 2
    second_call_messages = provider.received_messages[1]
    assert second_call_messages[-1]["role"] == "user"
    assert "forbidden call: __import__" in second_call_messages[-1]["content"]

    row = store._conn.execute("SELECT status FROM candidates ORDER BY id DESC LIMIT 1").fetchone()
    assert row["status"] != "rejected_at_stage0"


def test_stage0_violation_falls_through_to_rejection_after_repairs_exhausted(monkeypatch, store):
    """If every repair attempt still violates validate_candidate_source, the candidate must land
    at the same rejected_at_stage0 outcome run_funnel's own stage0 check would produce -- and
    run_funnel must never actually be invoked, since the violation is already known."""
    _patch_baseline(monkeypatch)

    def _fail_if_called(*a, **kw):
        raise AssertionError("run_funnel must not run on a candidate that already failed stage0")

    monkeypatch.setattr(loop_module, "run_funnel", _fail_if_called)

    provider = _AlwaysForbiddenLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, llm_max_repair_attempts=1
    )

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert provider.calls == 2

    candidate_row = store._conn.execute(
        "SELECT status FROM candidates ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert candidate_row["status"] == "rejected_at_stage0"

    metrics_row = store._conn.execute(
        "SELECT stage, error FROM candidate_metrics ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert metrics_row["stage"] == "stage0"
    assert metrics_row["error"] == "forbidden call: __import__(...)"


def test_clean_candidate_costs_no_extra_calls_from_the_validation_check(monkeypatch, store):
    """Regression guard: a candidate whose first response is already clean must cost exactly one
    LLM call -- validate_candidate_source passing on the first attempt must not itself trigger a
    repair round, and run_funnel must actually run (proving the new stage0 short-circuit doesn't
    fire for clean code)."""
    _patch_baseline(monkeypatch)
    funnel_calls = {"n": 0}

    def _counting_pass(*a, **kw):
        funnel_calls["n"] += 1
        return _passing_funnel_result(0.5)

    monkeypatch.setattr(loop_module, "run_funnel", _counting_pass)

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert provider.calls == 1
    assert funnel_calls["n"] == 1


def test_initial_prompt_puts_archive_digest_and_rest_behind_cache_control_breakpoints(
    monkeypatch, store
):
    """The archive digest is identical across every candidate a generation samples concurrently
    (and across a candidate's own repair-retry continuations), unlike the parent/inspiration
    blocks or the budget summary -- it needs its own `cache_control` breakpoint, as the first
    content block of the first user message, so those calls can share a cache read on it instead
    of reprocessing it from scratch every time. `rest` (the second block) gets its own breakpoint
    too: Anthropic's breakpoints are cumulative, so this caches digest+rest together, letting a
    candidate's own repair-retry continuations (which resend both blocks byte-identical) read the
    whole first message from cache instead of rebilling it at full price."""
    _patch_baseline(monkeypatch)
    provider = _MessageRecordingLLMProvider()

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    first_call_messages = provider.received_messages[0]
    content = first_call_messages[0]["content"]
    assert isinstance(content, list)
    assert len(content) == 2
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert "Archive digest" in content[0]["text"]
    assert content[1]["cache_control"] == {"type": "ephemeral"}


def test_direction_and_digest_sample_wired_per_slot_when_enabled(monkeypatch, store):
    """Phase 2.1/2.2 end-to-end wiring (docs/ROADMAP.md Track A): with both dials on, each of a
    generation's slots must receive its OWN direction paragraph and its own (deterministically
    subsampled) digest in the actual LLM call content -- not the generation-shared values every
    prior phase used -- and `parent_samples` must persist both per-slot."""
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    provider = _MessageRecordingLLMProvider()

    run_evolution(
        generations=1,
        population=3,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=Budgets(
            max_llm_calls_per_generation=10,
            max_external_spend_usd=1000.0,
            max_concurrent_candidates=1,
            llm_max_repair_attempts=0,
        ),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        prompting_config=PromptingConfig(
            direction_assignment_enabled=True,
            contrarian_every_n_generations=1,  # fires every generation, including this one
            digest_sample_k=1,
        ),
    )

    assert provider.calls == 3
    directions_seen = []
    for messages in provider.received_messages:
        rest_text = messages[0]["content"][1]["text"]
        assert "Assigned direction for this attempt:" in rest_text
        assert "CONTRARIAN MODE" in rest_text
        directions_seen.append(rest_text)
    # Slots 0/1/2 rotate through distinct DIRECTION_POOL entries (population <= pool size).
    assert len(set(directions_seen)) == 3

    rows = store._conn.execute(
        "SELECT slot, direction, digest_sample_ids FROM parent_samples "
        "WHERE generation = 1 ORDER BY slot"
    ).fetchall()
    assert len(rows) == 3
    for row in rows:
        assert row["direction"] is not None
        assert row["digest_sample_ids"] is not None


def test_direction_and_digest_sample_absent_when_flags_off(monkeypatch, store):
    """Default config (both new dials off) must leave `parent_samples.direction`/
    `digest_sample_ids` NULL and the prompt unchanged -- back-compat for every run before Phase
    2.1/2.2 existed."""
    _patch_baseline(monkeypatch)
    provider = _MessageRecordingLLMProvider()

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=Budgets(
            max_llm_calls_per_generation=10,
            max_external_spend_usd=1000.0,
            llm_max_repair_attempts=0,
        ),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    rest_text = provider.received_messages[0][0]["content"][1]["text"]
    assert "Assigned direction for this attempt:" not in rest_text

    row = store._conn.execute(
        "SELECT direction, digest_sample_ids FROM parent_samples WHERE generation = 1"
    ).fetchone()
    assert row["direction"] is None
    assert row["digest_sample_ids"] is None


def test_champion_promotes_only_on_significant_fitness_improvement(monkeypatch, store):
    # Gen 1's candidate recovers 4/8 items (F=0.5 vs baseline's 0.0), gen 2's recovers 8/8 (a
    # strict superset of gen 1's recoveries, so every paired-bootstrap resample is positive) --
    # both promotions must clear the Holm-corrected bootstrap.
    call_specs = iter([0.5, 0.99])
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(
        loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(next(call_specs))
    )

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    summary = run_evolution(
        generations=2,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert summary.champion_history[1].promoted is True
    assert summary.champion_history[1].champion_candidate_id is not None
    assert summary.champion_history[2].promoted is True
    assert summary.final_champion_recall_score == pytest.approx(0.99)


def test_champion_does_not_promote_within_margin(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.001))

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    funnel_config = FunnelConfig(min_champion_margin=0.5)  # effectively unreachable margin

    summary = run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )

    assert summary.champion_history[1].promoted is False
    assert summary.champion_history[1].champion_candidate_id is None


class _RepeatingLLMProvider:
    """Always returns the exact same source -- the scenario duplicate-candidate detection exists
    for, distinct from FakeLLMProvider which now varies its output per call."""

    model = "fake-model"

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def generate(self, system, messages):
        with self._lock:
            self.calls += 1
        return LLMResponse(
            text=_CANNED_RESPONSE_TEXT, input_tokens=10, output_tokens=10, model=self.model
        )


def test_duplicate_candidate_source_is_skipped_without_running_funnel(monkeypatch, store):
    """The LLM has no visibility into anything beyond the last 5 candidates, so nothing else
    stops it proposing an exact repeat of an earlier candidate's source. This provider always
    returns the same canned source -- confirm the funnel (the expensive, minutes-long step) only
    actually runs once, and the repeat is persisted as skipped_duplicate rather than silently
    dropped or re-scored."""
    _patch_baseline(monkeypatch)
    funnel_calls = {"n": 0}

    def fake_run_funnel(*a, **kw):
        funnel_calls["n"] += 1
        return _passing_funnel_result(0.5)

    monkeypatch.setattr(loop_module, "run_funnel", fake_run_funnel)

    provider = _RepeatingLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )

    run_evolution(
        generations=1,
        population=3,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert funnel_calls["n"] == 1
    statuses = [r["status"] for r in store.get_recent_candidates(10)]
    assert statuses.count("skipped_duplicate") == 2


def test_skip_duplicate_candidates_dial_disables_deduplication(monkeypatch, store):
    """`skip_duplicate_candidates=False` is the escape hatch (e.g. to explicitly test LLM
    repeatability) -- confirm every proposal still runs the funnel when it's off, even with
    identical source each time."""
    _patch_baseline(monkeypatch)
    funnel_calls = {"n": 0}

    def fake_run_funnel(*a, **kw):
        funnel_calls["n"] += 1
        return _passing_funnel_result(0.5)

    monkeypatch.setattr(loop_module, "run_funnel", fake_run_funnel)

    provider = _RepeatingLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=10,
        max_external_spend_usd=1000.0,
        max_concurrent_candidates=1,
        skip_duplicate_candidates=False,
    )

    run_evolution(
        generations=1,
        population=3,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert funnel_calls["n"] == 3


def test_second_run_sharing_a_store_does_not_inherit_first_runs_generation_budget(
    monkeypatch, store
):
    """Regression test: two live `evolve` invocations sharing the same DB file (the default --
    dedup/lineage want that persistence) both restart their generation counter at 1. Before
    run_id scoping, the second invocation's max_llm_calls_per_generation check would see the
    first invocation's already-exhausted generation-1 call count and refuse to make any new LLM
    calls at all, evaluating zero candidates -- exactly what happened on two separate live runs
    before this was diagnosed. Confirm a second run_evolution() call against the same store, with
    a call cap that only fits ONE run's worth of calls, still evaluates candidates normally."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))

    budgets = Budgets(
        max_llm_calls_per_generation=3, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )

    first = run_evolution(
        generations=1,
        population=3,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )
    assert first.champion_history[1].candidates_tried == 3
    assert first.stop_reason is None

    second = run_evolution(
        generations=1,
        population=3,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )
    assert second.champion_history[1].candidates_tried == 3
    assert second.stop_reason is None


def test_budget_stop_halts_before_exceeding_call_cap(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=1, max_external_spend_usd=1000.0)

    summary = run_evolution(
        generations=1,
        population=5,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    assert store.total_llm_calls_this_generation(1) <= budgets.max_llm_calls_per_generation
    assert summary.stop_reason is not None


def test_lineage_parent_id_recorded(monkeypatch, store):
    """parent_id is now true genealogy -- the sampled parent cluster's representative. Gen 1's
    candidate can only descend from the baseline (parent_id NULL); after it enters the archive
    and gets promoted, later candidates sampling it as parent record its id. Also confirms the
    parent_samples audit table mirrors the same lineage per (generation, slot)."""
    call_specs = iter([0.5, 0.99])
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(
        loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(next(call_specs))
    )

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    summary = run_evolution(
        generations=2,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    gen1_champion_id = summary.champion_history[1].champion_candidate_id
    gen2_champion_id = summary.champion_history[2].champion_candidate_id
    assert gen1_champion_id is not None
    assert gen2_champion_id is not None
    assert gen2_champion_id != gen1_champion_id

    rows = store._conn.execute("SELECT id, parent_id FROM candidates ORDER BY id ASC").fetchall()
    parent_by_id = {r["id"]: r["parent_id"] for r in rows}
    assert parent_by_id[gen1_champion_id] is None  # descended from the baseline cluster

    samples = store._conn.execute(
        "SELECT generation, slot, parent_candidate_id FROM parent_samples ORDER BY generation, slot"
    ).fetchall()
    assert [(s["generation"], s["slot"]) for s in samples] == [(1, 0), (2, 0)]


def test_run_generation_and_promotion_records_persisted_on_promotion(monkeypatch, store):
    """Milestone 4 data-layer test: a run that includes at least one promotion must leave a
    queryable `runs` row, a `generations` row per generation (including generation 0, the
    baseline), and a `promotion_attempts` row for every generation where a candidate actually
    passed -- previously all of this only existed in-memory (EvolutionSummary) or in
    evolve_summary.json, lost once the process exited."""
    _patch_baseline(monkeypatch)
    call_specs = iter([0.5, 0.99])
    monkeypatch.setattr(
        loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(next(call_specs))
    )

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    summary = run_evolution(
        generations=2,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    run_row = store._conn.execute("SELECT * FROM runs").fetchone()
    assert run_row is not None
    assert run_row["generations_requested"] == 2
    assert run_row["population"] == 1
    assert run_row["model"] == "fake-model"
    assert run_row["dataset_name"] == "test"
    assert run_row["finished_at"] is not None
    assert run_row["total_llm_calls"] == 2
    assert run_row["final_champion_recall_score"] == pytest.approx(
        summary.final_champion_recall_score
    )

    gen_rows = store._conn.execute(
        "SELECT generation, promoted FROM generations ORDER BY generation"
    ).fetchall()
    assert [r["generation"] for r in gen_rows] == [0, 1, 2]
    assert gen_rows[0]["promoted"] == 0  # baseline

    attempt_rows = store._conn.execute(
        "SELECT generation FROM promotion_attempts ORDER BY generation"
    ).fetchall()
    assert [r["generation"] for r in attempt_rows] == [
        1,
        2,
    ]  # both generations had a passing candidate


def test_run_persists_selection_config_hash_and_changes_with_q(monkeypatch, store):
    """Mirrors manifest_hash/funnel_config_hash: a run's selection_config_hash must be populated,
    and must differ when SelectionConfig.q differs -- otherwise a resume/cache lookup could
    silently span a q change that makes prior fitness values not comparable."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.0))
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        selection_config=SelectionConfig(q=0.10),
    )
    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=2,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        selection_config=SelectionConfig(q=0.20),
    )

    rows = store._conn.execute(
        "SELECT seed, selection_config_hash FROM runs ORDER BY seed"
    ).fetchall()
    assert rows[0]["selection_config_hash"] is not None
    assert rows[1]["selection_config_hash"] is not None
    assert rows[0]["selection_config_hash"] != rows[1]["selection_config_hash"]


def test_promotion_attempt_records_not_significant_as_near_miss(monkeypatch, store):
    """A candidate whose F beats the champion's but whose paired-bootstrap p-value fails the
    Holm-corrected test must still get a promotion_attempts row (promoted=0,
    test_kind='paired_bootstrap_holm') -- otherwise this class of near-miss is invisible to the
    dashboard. One recovered item out of 8, concentrated on one of two stars, is a real-but-tiny
    delta the 2-star bootstrap cannot call significant."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(
        loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.0, n_recovered=1)
    )

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    row = store._conn.execute(
        "SELECT significant, promoted, test_kind, p_value FROM promotion_attempts"
    ).fetchone()
    assert row is not None
    assert row["significant"] == 0
    assert row["promoted"] == 0
    assert row["test_kind"] == "paired_bootstrap_holm"
    assert row["p_value"] > 0.05


def _stage3_result_with_control_score(
    score: float, control_top_score: float
) -> CandidateFunnelResult:
    """Like `_passing_funnel_result`, but with a caller-controlled (rather than always-low)
    control-row top_score -- needed to make a candidate's OWN pAUC(q) (fitness.py::partial_auc,
    computed against its own control/positive score separation) come out high or low on purpose,
    independent of its F(q)."""
    result = _passing_funnel_result(score)
    rows = [
        {**row, "top_score": control_top_score} if row["case"] == "control" else row
        for row in result.stage3_raw_rows
    ]
    return CandidateFunnelResult(
        stage_reached=result.stage_reached,
        passed=result.passed,
        recall_by_case=result.recall_by_case,
        recall_score=result.recall_score,
        error=result.error,
        runtime_exceeded=result.runtime_exceeded,
        static_violations=result.static_violations,
        stage3_raw_rows=rows,
    )


def _stage3_result_with_fractional_fpr(
    score: float, n_control_flagged: int, n_control_total: int = 32
) -> CandidateFunnelResult:
    """Like `_stage3_result_with_control_score`, but supports a FRACTIONAL contamination level
    (not just all-or-nothing) by flagging only `n_control_flagged` of `n_control_total` control
    rows as scoring above the candidate's own recovered items (50.0, from
    `_passing_funnel_result`'s recovered rows) -- the rest score well below both that and F(q)'s
    own (1-q) quantile threshold. `n_control_total` sets the granularity of the resulting pAUC(q)
    value: pAUC(q) for a fully-recovering candidate contaminated at `n_control_flagged/n_control_
    total` (when that fraction is below q) works out to `1 - (n_control_flagged/n_control_total)/q`
    (see fitness.py::partial_auc) -- a large `n_control_total` is used where a test needs a small,
    precisely-controlled pAUC delta rather than the coarse all-or-nothing swing
    `_stage3_result_with_control_score` gives."""
    result = _passing_funnel_result(score)
    non_control_rows = [row for row in result.stage3_raw_rows if row["case"] != "control"]
    per_star = n_control_total // 2
    # Flags interleaved evenly across both stars (flat_index = i*2 + star_idx alternates v0/v1)
    # rather than front-loaded onto v0 alone -- the paired star-level bootstrap
    # (statistics.py::paired_bootstrap_delta) resamples whole stars, so concentrating every
    # contaminated control on one star means a same-star-twice resample is either fully clean or
    # fully contaminated, swinging delta_observed wildly between resamples and swamping an
    # otherwise-real, stable effect with pure star-assignment noise.
    control_rows = [
        {
            "tic_id": tic,
            "seed": 1 + 500_000 * i,
            "case": "control",
            "injected_rp_rs": None,
            "true_period_days": None,
            "recovered_period_days": None,
            "status": None,
            "top_score": 55.0 if (i * 2 + star_idx) < n_control_flagged else 1.0 + 0.01 * i,
        }
        for star_idx, tic in enumerate(("v0", "v1"))
        for i in range(per_star)
    ]
    return CandidateFunnelResult(
        stage_reached=result.stage_reached,
        passed=result.passed,
        recall_by_case=result.recall_by_case,
        recall_score=result.recall_score,
        error=result.error,
        runtime_exceeded=result.runtime_exceeded,
        static_violations=result.static_violations,
        stage3_raw_rows=non_control_rows + control_rows,
    )


def test_pauc_regression_beyond_tolerance_is_not_promoted(monkeypatch, store):
    """A candidate with a strictly better F(q) than the champion but a pAUC(q) regression well
    beyond `pauc_regression_tolerance` (default 0.05) must NOT be promoted -- gating now excludes
    it from winner selection entirely, not just flags it for review."""
    _patch_baseline(monkeypatch)

    results = iter(
        [
            _stage3_result_with_control_score(0.5, control_top_score=1.0),  # gen1: clean champion
            # gen2: 95/1000 controls contaminated -> pauc(q=0.1) = 1 - (95/1000)/0.1 = 0.05, a
            # 0.45 regression vs the champion's 0.5. (This used to put every control at exactly
            # the recovered items' score; Phase 5.5-A2 made that fixture score F(q) = 0 -- the
            # tied mass now sits ON tau and no longer counts as recovered -- so it could not act
            # as a high-F, low-pAUC candidate any more. Fractional contamination keeps F high.)
            _stage3_result_with_fractional_fpr(0.99, n_control_flagged=95, n_control_total=1000),
        ]
    )
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: next(results))

    run_evolution(
        generations=2,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    gen2_row = store._conn.execute(
        "SELECT promoted, pauc, champion_pauc_before, pauc_regression_flagged "
        "FROM promotion_attempts WHERE generation = 2"
    ).fetchone()
    assert gen2_row is not None
    assert gen2_row["promoted"] == 0  # gated -- the flag now blocks
    assert gen2_row["pauc"] == pytest.approx(0.05)
    assert gen2_row["champion_pauc_before"] == pytest.approx(0.5)
    assert gen2_row["pauc_regression_flagged"] == 1


def test_pauc_gated_candidate_is_tagged_in_archive_not_just_promotion_attempts(monkeypatch, store):
    """A candidate gated on pAUC regression (see test_pauc_regression_beyond_tolerance_is_not_
    promoted above) must ALSO be tagged in its own archive entry -- not just recorded in
    promotion_attempts -- so future parent/inspiration sampling can see the gate outcome."""
    _patch_baseline(monkeypatch)

    results = iter(
        [
            _stage3_result_with_control_score(0.5, control_top_score=1.0),  # gen1: clean champion
            _stage3_result_with_fractional_fpr(  # gen2: pauc 0.5 -> 0.05
                0.99, n_control_flagged=95, n_control_total=1000
            ),
        ]
    )
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: next(results))

    manifest = _manifest()
    funnel_config = FunnelConfig()
    run_evolution(
        generations=2,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0),
        funnel_config=funnel_config,
        pricing=_PRICING,
    )

    scope_key = (
        f"{loop_module._hash_manifest(manifest)}:{loop_module._hash_funnel_config(funnel_config)}:1"
    )
    gen2_candidate_id = store._conn.execute(
        "SELECT candidate_id FROM promotion_attempts WHERE generation = 2"
    ).fetchone()["candidate_id"]

    archive_row = next(
        row
        for row in store.get_active_archive(scope_key)
        if row["candidate_id"] == gen2_candidate_id
    )
    assert archive_row["pauc_gated"] is True
    assert archive_row["pauc"] == pytest.approx(0.05)
    assert archive_row["pauc_gated_vs_champion_pauc"] == pytest.approx(0.5)


def test_pauc_regression_within_tolerance_is_promoted_normally(monkeypatch, store):
    """A small pAUC(q) regression that stays within `pauc_regression_tolerance` (default 0.05)
    must not be flagged or gated -- this is the noise-level case the nonzero default exists to
    protect, per SelectionConfig.pauc_regression_tolerance's own docstring."""
    _patch_baseline(monkeypatch)

    results = iter(
        [
            _stage3_result_with_control_score(
                0.5, control_top_score=1.0
            ),  # gen1: clean champion, pauc=0.5
            # gen2: 53/1000 controls contaminated -> pauc(q=0.1) = 1 - (53/1000)/0.1 = 0.47,
            # a 0.03 regression vs the champion's 0.5 -- within the 0.05 tolerance.
            _stage3_result_with_fractional_fpr(0.99, n_control_flagged=53, n_control_total=1000),
        ]
    )
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: next(results))

    run_evolution(
        generations=2,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    gen2_row = store._conn.execute(
        "SELECT promoted, pauc, champion_pauc_before, pauc_regression_flagged "
        "FROM promotion_attempts WHERE generation = 2"
    ).fetchone()
    assert gen2_row is not None
    assert gen2_row["pauc"] == pytest.approx(0.47)
    assert gen2_row["champion_pauc_before"] == pytest.approx(0.5)
    assert gen2_row["pauc_regression_flagged"] == 0  # 0.03 regression < 0.05 tolerance
    assert gen2_row["promoted"] == 1  # not gated


def test_pauc_gating_prefers_clean_lower_fitness_over_flagged_higher_fitness(monkeypatch, store):
    """With two significant candidates in one generation where the higher-F one is pAUC-regressed
    beyond tolerance and the lower-F one is clean, the clean one must be promoted instead of the
    generation ending with no promotion at all."""
    _patch_baseline(monkeypatch)

    # Gen1 (population=2): both candidates score 0.5 (the same magnitude the existing
    # population=1 promotion tests already confirm is reliably significant vs the zero-recall
    # fake baseline), clean controls -- establishes a champion with pauc=0.5.
    # Gen2 (population=2): one candidate is a clean improvement (F=0.7, pauc=0.75); the other is
    # an even bigger improvement (F=0.99) but with pauc regressed well beyond tolerance (pauc=0.05,
    # from 95/1000 contaminated controls) -- higher F, but must lose to the clean one rather than
    # blocking promotion outright.
    results = iter(
        [
            _stage3_result_with_control_score(0.5, control_top_score=1.0),
            _stage3_result_with_control_score(0.5, control_top_score=1.0),
            _stage3_result_with_control_score(0.7, control_top_score=1.0),
            _stage3_result_with_fractional_fpr(0.99, n_control_flagged=95, n_control_total=1000),
        ]
    )
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: next(results))

    run_evolution(
        generations=2,
        population=2,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    gen2_rows = store._conn.execute(
        "SELECT candidate_score, pauc, pauc_regression_flagged, promoted, significant "
        "FROM promotion_attempts WHERE generation = 2"
    ).fetchall()
    assert len(gen2_rows) == 2
    flagged_row = next(r for r in gen2_rows if r["pauc_regression_flagged"] == 1)
    clean_row = next(r for r in gen2_rows if r["pauc_regression_flagged"] == 0)

    assert flagged_row["significant"] == 1  # eligible on its own merits, excluded only by the gate
    assert flagged_row["candidate_score"] > clean_row["candidate_score"]  # higher F...
    assert flagged_row["promoted"] == 0  # ...but gated
    assert clean_row["promoted"] == 1  # the clean, lower-F candidate wins instead


def test_cache_hit_skips_run_baseline_benchmark_call(monkeypatch, store):
    """Second invocation with an identical manifest/seed/funnel_config must not recompute the
    BLS baseline benchmark -- it should be served from the store's baseline_cache instead."""
    call_counter = {"n": 0}
    _patch_baseline(monkeypatch, call_counter)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))

    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    funnel_config = FunnelConfig()

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    calls_after_first = call_counter["n"]
    assert calls_after_first > 0  # 1 dev call + stage3_injection_seeds validation calls

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    assert call_counter["n"] == calls_after_first  # no new baseline calls on a cache hit


def test_cache_miss_still_calls_run_baseline_benchmark_on_different_seed(monkeypatch, store):
    """A different seed on the second invocation must be a genuine cache miss -- confirms the
    cache key is actually scoped by seed, not just manifest/funnel_config."""
    call_counter = {"n": 0}
    _patch_baseline(monkeypatch, call_counter)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))

    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    funnel_config = FunnelConfig()

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    calls_after_first = call_counter["n"]
    assert calls_after_first > 0

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=2,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    assert call_counter["n"] > calls_after_first  # different seed -> real cache miss


def test_two_seeds_same_manifest_and_funnel_config_do_not_pool_into_one_archive_scope(
    monkeypatch, store
):
    """Regression test for the archive scope_key seed-scoping bug: two `run_evolution` calls
    against the same manifest/funnel_config but different `--seed` must land in two disjoint
    archive scopes, not one pooled scope -- their behavioral-signature universes are computed
    over different (tic_id, seed, case) items (funnel.py's stage3 injection seeds are derived
    from the ambient seed), so pooling them would compare signatures computed over incomparable
    universes."""
    _patch_baseline(monkeypatch)

    # Patched in BOTH loop_module's and carry_over_module's own imported bindings -- each module
    # imports `run_funnel` directly from funnel.py, so patching one name doesn't intercept the
    # other's calls. The second run_evolution call below has a different seed, which is itself a
    # scope change, so evolve's auto-carry-over (see carry_over.py) also calls run_funnel.
    def _fake_run_funnel(source_code, manifest, cache_dir, seed, *a, **kw):
        return _passing_funnel_result_for_seed(0.5, seed)

    monkeypatch.setattr(loop_module, "run_funnel", _fake_run_funnel)
    monkeypatch.setattr(carry_over_module, "run_funnel", _fake_run_funnel)

    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    # A fresh FakeLLMProvider's first call embeds the same "call 1" marker as the first run's --
    # bump the call counter so the second run's candidate source is distinct, or
    # Budgets.skip_duplicate_candidates (a GLOBAL, not per-seed, dedup) would skip it before it
    # ever reaches stage3/gets archived, which is not what this test is checking.
    provider_2 = FakeLLMProvider()
    provider_2.calls = 100
    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=2,
        llm_provider=provider_2,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )

    manifest_hash = loop_module._hash_manifest(manifest)
    funnel_config_hash = loop_module._hash_funnel_config(funnel_config)
    old_scope_key = f"{manifest_hash}:{funnel_config_hash}"  # pre-fix, seed-less format
    scope_key_seed1 = f"{old_scope_key}:1"
    scope_key_seed2 = f"{old_scope_key}:2"

    assert store.get_active_archive(old_scope_key) == []

    entries_1 = store.get_active_archive(scope_key_seed1)
    entries_2 = store.get_active_archive(scope_key_seed2)
    assert entries_1
    assert entries_2

    candidate_ids_1 = {row["candidate_id"] for row in entries_1 if row["candidate_id"] is not None}
    candidate_ids_2 = {row["candidate_id"] for row in entries_2 if row["candidate_id"] is not None}
    assert candidate_ids_1
    assert candidate_ids_2
    assert candidate_ids_1.isdisjoint(candidate_ids_2)

    # Each seed's own baseline row is independent -- not shared/pooled across scopes.
    baseline_1 = [row for row in entries_1 if row["status"] == "baseline"]
    baseline_2 = [row for row in entries_2 if row["status"] == "baseline"]
    assert len(baseline_1) == 1
    assert len(baseline_2) == 1


def test_resumed_champion_equals_prior_invocations_promoted_candidate(monkeypatch, store):
    """A first invocation that promotes a candidate must have that candidate resumed as the
    SECOND invocation's gen-0 champion (same manifest/seed/funnel_config) -- not the raw BLS
    baseline. The second invocation's candidate deliberately scores below the resumed champion,
    so it cannot itself be promoted; any non-baseline gen-0 champion must therefore have come
    from resuming the first invocation's result."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(
        loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5, all_recovered=True)
    )

    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    funnel_config = FunnelConfig(min_champion_margin=0.0625)

    first = run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    assert first.champion_history[1].promoted is True
    promoted_id = first.champion_history[1].champion_candidate_id
    assert promoted_id is not None

    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.4))
    second = run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )

    assert second.champion_history[0].champion_candidate_id == promoted_id
    assert second.champion_history[0].champion_recall_score == pytest.approx(
        first.final_champion_recall_score
    )
    assert (
        second.champion_history[1].promoted is False
    )  # 0.4 < resumed champion's 0.5, correctly not promoted


def test_different_seed_does_not_reuse_champion(monkeypatch, store):
    """A different seed on the second invocation must fall back to the fresh BLS baseline as
    gen-0's champion, despite a promoted champion existing for the original seed."""
    _patch_baseline(monkeypatch)

    # Patched in both loop_module's and carry_over_module's own imported bindings -- the second
    # run below has a different seed (a scope change), so evolve's auto-carry-over also calls
    # run_funnel; carrying a candidate over does not affect champion resumption (a separate
    # mechanism), so this test's assertion is unaffected by carry-over being enabled.
    def _fake_run_funnel(*a, **kw):
        return _passing_funnel_result(0.5, all_recovered=True)

    monkeypatch.setattr(loop_module, "run_funnel", _fake_run_funnel)
    monkeypatch.setattr(carry_over_module, "run_funnel", _fake_run_funnel)

    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    funnel_config = FunnelConfig(min_champion_margin=0.0625)

    first = run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    assert first.champion_history[1].promoted is True

    second = run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=2,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    assert second.champion_history[0].champion_candidate_id is None


def test_fresh_start_flag_forces_baseline_recompute_and_ignores_champion(monkeypatch, store):
    """`fresh_start=True` must bypass BOTH the baseline cache and champion resume, even when a
    matching prior invocation (same manifest/seed/funnel_config) exists."""
    call_counter = {"n": 0}
    _patch_baseline(monkeypatch, call_counter)
    monkeypatch.setattr(
        loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5, all_recovered=True)
    )

    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    funnel_config = FunnelConfig(min_champion_margin=0.0625)

    first = run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    assert first.champion_history[1].promoted is True
    calls_after_first = call_counter["n"]

    second = run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        fresh_start=True,
    )
    assert (
        call_counter["n"] > calls_after_first
    )  # baseline recomputed despite a matching cache entry
    assert second.champion_history[0].champion_candidate_id is None  # resume bypassed


def _mark_run_unfinished(store, run_id: str) -> None:
    """Simulates a crashed invocation: `finish_run` was never reached, so `finished_at` stays
    NULL -- exactly the state `get_last_completed_generation` looks for as a resume target."""
    store._conn.execute("UPDATE runs SET finished_at = NULL WHERE run_id = ?", (run_id,))
    store._conn.commit()


def _only_run_id(store) -> str:
    row = store._conn.execute("SELECT run_id FROM runs").fetchone()
    return row["run_id"]


def test_resume_continues_generation_counter_under_same_run_id(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=2,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    second = run_evolution(
        generations=2,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    generations_seen = {
        row["generation"]
        for row in store._conn.execute(
            "SELECT generation FROM generations WHERE run_id = ?", (run_id,)
        ).fetchall()
    }
    assert generations_seen == {0, 1, 2, 3, 4}
    assert [r.generation for r in second.champion_history] == [2, 3, 4]
    n_runs = store._conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()["n"]
    assert n_runs == 1


def test_resume_leaves_terminal_status_candidates_from_a_partial_generation_alone(
    monkeypatch, store
):
    """Only `status='pending'` candidates are orphans that per-evaluation resume picks back up
    (see `get_orphaned_pending_candidates`) -- a candidate that already reached a terminal status
    (like `passed_stage3` here) before the crash is left exactly as-is, re-run or not."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    # An orphaned candidate at generation 2 -- the crashed attempt got this far but never wrote
    # the `generations` row for it, so `get_last_completed_generation` must still say "1", not "2".
    orphan_id = store.insert_candidate(
        2, None, "orphan hypothesis", "ORPHAN_SOURCE", "passed_stage3", run_id=run_id
    )

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    gen2_row = store._conn.execute(
        "SELECT generation FROM generations WHERE run_id = ? AND generation = 2", (run_id,)
    ).fetchone()
    assert gen2_row is not None  # generation 2 was actually (re-)run, not skipped as "already done"

    all_source = store.get_all_source_code()
    assert "ORPHAN_SOURCE" in all_source  # orphan remains visible, not dropped
    orphan_candidate = store._conn.execute(
        "SELECT id FROM candidates WHERE id = ?", (orphan_id,)
    ).fetchone()
    assert orphan_candidate is not None


def test_resume_resumes_orphaned_pending_candidate_without_new_llm_call(monkeypatch, store):
    """The core per-evaluation idempotent resume behavior: a `status='pending'` orphan at the
    resume target generation gets picked back up via `_resume_one_candidate` (no new LLM call,
    same candidate_id) instead of being abandoned in favor of a freshly-generated candidate."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    orphan_id = store.insert_candidate(
        2, None, "orphan hypothesis", "ORPHAN_SOURCE", "pending", run_id=run_id
    )

    calls = []

    def _recording_run_funnel(source, *a, **kw):
        calls.append((source, kw.get("completed_by_stage")))
        return _passing_funnel_result(0.01)

    monkeypatch.setattr(loop_module, "run_funnel", _recording_run_funnel)
    resume_provider = FakeLLMProvider()

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=resume_provider,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    # population=1 was already fully covered by the one orphan -- no fresh LLM-generated
    # candidate was needed.
    assert resume_provider.calls == 0
    orphan_calls = [c for c in calls if c[0] == "ORPHAN_SOURCE"]
    assert len(orphan_calls) == 1
    assert orphan_calls[0][1] == {}  # no prior evaluation_events recorded for this orphan

    orphan_status = store._conn.execute(
        "SELECT status FROM candidates WHERE id = ?", (orphan_id,)
    ).fetchone()["status"]
    assert orphan_status != "pending"


def test_resume_one_candidate_threads_approach_axis_from_orphan_row(monkeypatch, store):
    """Regression (found by /code-review on PR #80): the orphan/resume path must normalize and
    thread `approach_axis` from the persisted candidate row into the resumed candidate's
    `_CandidateEvalResult` -- previously it silently fell back to UNSPECIFIED_AXIS even though the
    DB row already held the real value from the original (crashed) attempt's `insert_candidate`
    call, which would make grid-novelty admission diverge before vs. after a restart on identical
    data. `orphan["approach_axis"]` is re-normalized here (not re-extracted -- there is no LLM
    response to extract from on a resume)."""
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))

    orphan = {
        "id": store.insert_candidate(
            1, None, "orphan hypothesis", "ORPHAN_SOURCE", "pending", approach_axis="search"
        ),
        "source_code": "ORPHAN_SOURCE",
        "hypothesis": "orphan hypothesis",
        "approach_axis": "search",
    }
    result = loop_module._resume_one_candidate(
        gen=1,
        orphan=orphan,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        store=store,
        budgets=Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0),
        funnel_config=FunnelConfig(),
        baseline_dev_score=None,
        baseline_val_recall=[],
        log=lambda msg: None,
        run_id="run-1",
        star_cache=None,
    )
    assert result.approach_axis == "search"


def test_resume_one_candidate_normalizes_missing_or_legacy_approach_axis(monkeypatch, store):
    """A legacy/never-set orphan row (approach_axis absent or NULL) must fold to
    UNSPECIFIED_AXIS via normalize_approach_axis, not crash or leave a raw None on the result."""
    from meridia.llm.directions import UNSPECIFIED_AXIS

    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))

    orphan = {
        "id": store.insert_candidate(1, None, "orphan hypothesis", "ORPHAN_SOURCE", "pending"),
        "source_code": "ORPHAN_SOURCE",
        "hypothesis": "orphan hypothesis",
        "approach_axis": None,
    }
    result = loop_module._resume_one_candidate(
        gen=1,
        orphan=orphan,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        store=store,
        budgets=Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0),
        funnel_config=FunnelConfig(),
        baseline_dev_score=None,
        baseline_val_recall=[],
        log=lambda msg: None,
        run_id="run-1",
        star_cache=None,
    )
    assert result.approach_axis == UNSPECIFIED_AXIS


def test_get_orphaned_pending_candidates_select_includes_approach_axis(store):
    """The SELECT this PR added `approach_axis` to must actually return it in the row dict."""
    cid = store.insert_candidate(
        2, None, "h", "SRC", "pending", run_id="run-x", approach_axis="veto"
    )
    orphans = store.get_orphaned_pending_candidates("run-x", 2)
    assert len(orphans) == 1
    assert orphans[0]["id"] == cid
    assert orphans[0]["approach_axis"] == "veto"


def test_resume_population_shortfall_only_generates_missing_slots(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=3,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    store.insert_candidate(2, None, "h1", "TERMINAL_SOURCE", "rejected_at_stage2", run_id=run_id)
    store.insert_candidate(2, None, "h2", "ORPHAN_SOURCE", "pending", run_id=run_id)

    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    resume_provider = FakeLLMProvider()

    run_evolution(
        generations=1,
        population=3,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=resume_provider,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    # 1 terminal + 1 orphan already cover 2 of population=3 -- only 1 fresh LLM call needed.
    assert resume_provider.calls == 1
    gen2_count = store._conn.execute(
        "SELECT COUNT(*) AS n FROM candidates WHERE run_id = ? AND generation = 2", (run_id,)
    ).fetchone()["n"]
    assert gen2_count == 3


def test_resume_finishes_surplus_orphans_beyond_population(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    orphan1 = store.insert_candidate(2, None, "h1", "ORPHAN_1", "pending", run_id=run_id)
    orphan2 = store.insert_candidate(2, None, "h2", "ORPHAN_2", "pending", run_id=run_id)

    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    resume_provider = FakeLLMProvider()

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=resume_provider,
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    # already_covered (2 orphans) >= population (1) -- no new LLM candidates, but BOTH orphans
    # still get finished, not just capped at `population`.
    assert resume_provider.calls == 0
    statuses = {
        row["id"]: row["status"]
        for row in store._conn.execute(
            "SELECT id, status FROM candidates WHERE id IN (?, ?)", (orphan1, orphan2)
        ).fetchall()
    }
    assert statuses[orphan1] != "pending"
    assert statuses[orphan2] != "pending"


def test_resume_avoids_slot_collision_with_prior_parent_samples(monkeypatch, store):
    """A fresh candidate created during a resume must never draw an
    `archive.sample_parents(gen, slot)` slot a past attempt already drew (even one whose
    candidate is completely lost, e.g. crashed before `insert_candidate` ran) -- reusing that
    slot would silently reproduce that draw's exact parent/inspiration pair."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    store.insert_parent_sample(run_id, 2, 0, None, None, 0.5, "prior-key")

    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    slots = {
        row["slot"]
        for row in store._conn.execute(
            "SELECT slot FROM parent_samples WHERE run_id = ? AND generation = 2", (run_id,)
        ).fetchall()
    }
    assert slots == {0, 1}  # the fresh candidate drew slot 1, not colliding with the prior slot 0


def test_resume_champion_state_is_scoped_to_the_resumed_run_id_not_scope_wide(store):
    now = datetime.now(UTC).isoformat()
    store.insert_run("run-a", now, 2, 1, "fake-model", "test", 1, "mh", "fh")
    store.insert_run("run-b", now, 2, 1, "fake-model", "test", 1, "mh", "fh")

    cand_a = store.insert_candidate(1, None, "hyp a", "SOURCE_A", "passed_stage3", run_id="run-a")
    cand_b = store.insert_candidate(1, None, "hyp b", "SOURCE_B", "passed_stage3", run_id="run-b")

    store.insert_generation("run-a", 0, None, 0.0, 0.0, False, 0, None)
    store.insert_generation("run-a", 1, cand_a, 0.5, 0.1, True, 1, [{"x": 1}])

    # run-b's champion is later (higher id, "better" score) but must NOT leak into run-a's lookup.
    store.insert_generation("run-b", 0, None, 0.0, 0.0, False, 0, None)
    store.insert_generation("run-b", 1, cand_b, 0.9, 0.1, True, 1, [{"x": 2}])

    result = store.get_champion_state_as_of("run-a", 1)
    assert result["candidate_id"] == cand_a
    assert result["source_code"] == "SOURCE_A"


def test_resume_without_matching_prior_run_raises(store):
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    with pytest.raises(loop_module.ResumeTargetNotFoundError):
        run_evolution(
            generations=1,
            population=1,
            manifest=manifest,
            cache_dir=Path("."),
            seed=1,
            llm_provider=FakeLLMProvider(),
            store=store,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            resume=True,
        )


def test_resume_against_already_finished_run_raises(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    # The first invocation finished normally (finish_run was called) -- --resume must refuse to
    # bolt extra generations onto it rather than silently continuing a completed run.
    with pytest.raises(loop_module.ResumeTargetNotFoundError):
        run_evolution(
            generations=1,
            population=1,
            manifest=manifest,
            cache_dir=Path("."),
            seed=1,
            llm_provider=FakeLLMProvider(),
            store=store,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            resume=True,
        )


def test_resume_anchor_generation_record_uses_start_generation_not_zero(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=2,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    second = run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    assert second.champion_history[0].generation == 2  # the anchor -- NOT hardcoded 0
    assert second.champion_history[-1].generation == 3


def test_resume_lock_prevents_concurrent_run_on_same_run_id(monkeypatch, store, tmp_path):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    monkeypatch.setattr(loop_module, "_RUN_LOCK_ACQUIRE_TIMEOUT_SECONDS", 0.2)
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    lock_path = tmp_path / f"run_{run_id}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with pytest.raises(loop_module.RunAlreadyInProgressError):
            run_evolution(
                generations=1,
                population=1,
                manifest=manifest,
                cache_dir=tmp_path,
                seed=1,
                llm_provider=FakeLLMProvider(),
                store=store,
                budgets=budgets,
                funnel_config=funnel_config,
                pricing=_PRICING,
                resume=True,
            )
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)


def test_resume_lock_reclaims_a_stale_lock_left_by_a_dead_process(monkeypatch, store, tmp_path):
    """A hard-killed process (SIGKILL/OOM/power loss) never runs `_run_lock`'s `finally`, so its
    lock file would otherwise block every future `--resume` attempt forever -- exactly the crash
    scenario this feature exists for. A lock file recording a PID that's no longer alive must be
    reclaimed, not treated as a live holder."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_pid = dead_proc.pid
    dead_proc.wait()

    lock_path = tmp_path / f"run_{run_id}.lock"
    lock_path.write_text(str(dead_pid))

    result = run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    assert result.generations_run == 2
    assert not lock_path.exists()  # released normally after this (successful) run completed


def test_resume_with_different_population_raises_config_mismatch(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    with pytest.raises(loop_module.ResumeConfigMismatchError):
        run_evolution(
            generations=1,
            population=2,  # differs from the original invocation's population=1
            manifest=manifest,
            cache_dir=Path("."),
            seed=1,
            llm_provider=FakeLLMProvider(),
            store=store,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            resume=True,
        )


def test_resume_with_different_model_raises_config_mismatch(monkeypatch, store):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    class _DifferentModelProvider(FakeLLMProvider):
        model = "a-different-fake-model"

    with pytest.raises(loop_module.ResumeConfigMismatchError):
        run_evolution(
            generations=1,
            population=1,
            manifest=manifest,
            cache_dir=Path("."),
            seed=1,
            llm_provider=_DifferentModelProvider(),
            store=store,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            resume=True,
        )


def test_resume_reuses_same_run_id_so_crashed_generations_llm_calls_count_toward_budget(
    monkeypatch, store
):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    # A pre-crash LLM call already billed against generation 2 (the generation this resume will
    # re-attempt) under the SAME run_id -- must count toward this generation's call budget.
    store.insert_llm_call(None, 2, "fake-model", 10, 10, 0.0, run_id)

    tight_budgets = Budgets(max_llm_calls_per_generation=1, max_external_spend_usd=1000.0)
    provider = FakeLLMProvider()
    summary = run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=tight_budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        resume=True,
    )

    assert provider.calls == 0
    assert summary.stop_reason is not None
    assert "max_llm_calls_per_generation" in summary.stop_reason


def test_run_funnel_called_with_on_evaluation_and_it_writes_to_store(monkeypatch, store):
    """`_evaluate_one_candidate` must pass a non-None `on_evaluation` to `run_funnel`, and
    invoking that callback must result in a persisted `evaluation_events` row (via
    `store.insert_evaluation_event`) -- the loop.py <-> funnel.py wiring for PR2's live event
    stream."""
    from meridia.evolution.funnel import EvaluationEvent

    _patch_baseline(monkeypatch)
    captured_kwargs = {}

    def fake_run_funnel(
        source_code, manifest, cache_dir, seed, funnel_config, max_runtime, champion_dev_score, **kw
    ):
        captured_kwargs.update(kw)
        on_evaluation = kw.get("on_evaluation")
        assert on_evaluation is not None
        on_evaluation(
            EvaluationEvent(
                tic_id="v0",
                case="weak",
                seed=1,
                stage="stage3",
                status="exact",
                score=0.9,
                elapsed_seconds=0.1,
                timestamp="2026-01-01T00:00:00",
            )
        )
        return _passing_funnel_result(0.5, all_recovered=True)

    monkeypatch.setattr(loop_module, "run_funnel", fake_run_funnel)

    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    funnel_config = FunnelConfig(min_champion_margin=0.0625)
    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )

    assert captured_kwargs.get("on_evaluation") is not None
    row = store._conn.execute("SELECT * FROM evaluation_events").fetchone()
    assert row is not None
    assert row["tic_id"] == "v0"
    assert row["case_label"] == "weak"
    assert row["stage"] == "stage3"
    assert row["status"] == "exact"
    assert row["score"] == pytest.approx(0.9)


def test_pauc_gate_note_is_none_for_a_clean_entry():
    from meridia.evolution.archive import ArchiveEntry

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=5,
        fitness=0.5,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
    )
    assert loop_module._pauc_gate_note_for(entry) is None


def test_pauc_gate_note_names_the_pauc_values_for_a_gated_entry():
    from meridia.evolution.archive import ArchiveEntry

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=172,
        fitness=0.459,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        pauc=0.05,
        pauc_gated_vs_champion_pauc=0.717,
        pauc_gated=True,
    )
    note = loop_module._pauc_gate_note_for(entry)
    assert note is not None
    assert "was gated at insertion" in note
    assert "5%" in note
    assert "72%" in note  # 0.717 rounds to 72% at :.0% precision


def test_program_block_for_includes_pauc_gate_note_for_a_gated_entry():
    from meridia.evolution.archive import ArchiveEntry

    gated = ArchiveEntry(
        archive_id=1,
        signature="sig-a",
        candidate_id=172,
        fitness=0.459,
        threshold=None,
        recall_weak=0.6,
        recall_moderate=0.4,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
        pauc=0.05,
        pauc_gated_vs_champion_pauc=0.717,
        pauc_gated=True,
    )
    best = ArchiveEntry(
        archive_id=2,
        signature="sig-a",
        candidate_id=172,
        fitness=0.459,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
    )
    ctx = _make_ctx(best_entry=best)
    block = loop_module._program_block_for(gated, "PARENT program", ctx, [])
    assert "NOTE:" in block
    assert "was gated at insertion" in block


def test_program_block_for_omits_note_for_a_clean_entry():
    from meridia.evolution.archive import ArchiveEntry

    clean = ArchiveEntry(
        archive_id=1,
        signature="sig-a",
        candidate_id=5,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
    )
    ctx = _make_ctx(best_entry=clean)
    block = loop_module._program_block_for(clean, "PARENT program", ctx, [])
    assert "NOTE:" not in block


def test_program_block_for_shows_pauc_line_when_flag_on_for_non_challenger():
    """Phase 1.2: a non-challenger entry (no pauc_gate_note) still shows the pAUC/tau line when
    show_pauc_and_tau is on, since pauc is now computed unconditionally."""
    from meridia.evolution.archive import ArchiveEntry

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig-a",
        candidate_id=5,
        fitness=0.3,
        threshold=9.5,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
        pauc=0.312,
    )
    ctx = _make_ctx(best_entry=entry, show_pauc_and_tau=True, selection_q=0.10)
    block = loop_module._program_block_for(entry, "PARENT program", ctx, [])
    assert "Score-contrast pAUC(q=0.10): 0.312" in block
    assert "tau_q = 9.50" in block


def test_program_block_for_omits_pauc_line_when_flag_off():
    from meridia.evolution.archive import ArchiveEntry

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig-a",
        candidate_id=5,
        fitness=0.3,
        threshold=9.5,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
        pauc=0.312,
    )
    ctx = _make_ctx(best_entry=entry, show_pauc_and_tau=False)
    block = loop_module._program_block_for(entry, "PARENT program", ctx, [])
    assert "Score-contrast pAUC" not in block


# --- Phase 1.1: concrete_misses wiring in _program_block_for -----------------------------------


def _miss_rows_for(tau_target: float = 10.0) -> list[dict]:
    """Rows shaped to produce a mix of miss kinds against q=0.5 (single control -> tau ==
    tau_target under 'higher' interpolation)."""
    return [
        {
            "tic_id": "T1",
            "seed": 1,
            "case": "weak",
            "injected_rp_rs": 0.05,
            "true_period_days": 5.0,
            "recovered_period_days": 5.0,
            "status": "not_recovered",
            "top_score": 15.0,
        },
        {
            "tic_id": "C1",
            "seed": 1,
            "case": "control",
            "status": None,
            "top_score": tau_target,
        },
    ]


def test_program_block_for_parent_shows_concrete_misses_when_flag_on():
    from meridia.evolution.archive import ArchiveEntry

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=5,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
    )
    from meridia.llm.prompt_config import PromptingConfig

    ctx = loop_module._GenerationPromptContext(
        digest="",
        best_entry=entry,
        budget_summary="$0 spent; 0 calls",
        prompting=PromptingConfig(concrete_misses_limit=5),
        selection_q=0.5,
        stage3_rows_by_candidate={5: _miss_rows_for()},
    )
    block = loop_module._program_block_for(entry, "PARENT program", ctx, [], is_parent=True)
    assert "Specific cases this program misses" in block


# --- Phase 5.5-A: detector metadata (e.g. a `fallback` flag) wiring in _program_block_for ------


def test_program_block_for_parent_surfaces_fallback_metadata_flag():
    """A stage3 row carrying a non-empty, `fallback`-style detector metadata flag (as computed by
    the sandbox and threaded into `funnel.py`'s row dicts, see `_capped_row_metadata`) must reach
    the actual RENDERED program block text the LLM sees -- not just an internal row dict/data
    structure. This is the regression test for docs/ROADMAP.md 5.5-A's specific finding: this
    exact signal (a detector silently falling back) was previously computed and transported all
    the way to the row dict, but dropped before ever reaching the prompt."""
    from meridia.evolution.archive import ArchiveEntry
    from meridia.llm.prompt_config import PromptingConfig

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=5,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
    )
    rows = [
        {
            "tic_id": "T1",
            "seed": 1,
            "case": "easy",
            "injected_rp_rs": 0.12,
            "true_period_days": 5.0,
            "recovered_period_days": 5.0,
            "status": "exact",
            "top_score": 42.0,
            "metadata": {"fallback": True, "reason": "grid_defaults"},
        },
    ]
    ctx = loop_module._GenerationPromptContext(
        digest="",
        best_entry=entry,
        budget_summary="$0 spent; 0 calls",
        prompting=PromptingConfig(concrete_misses_limit=0),  # off, isolates this feature
        selection_q=0.5,
        stage3_rows_by_candidate={5: rows},
    )
    block = loop_module._program_block_for(entry, "PARENT program", ctx, [], is_parent=True)
    assert "Detector-reported diagnostic metadata" in block
    assert "FALLBACK=True" in block
    assert "TIC T1 easy seed 1" in block
    assert "reason='grid_defaults'" in block


def test_program_block_for_inspiration_never_shows_diagnostic_metadata():
    """Show-once (D8): diagnostic metadata is rendered for the PARENT block only, mirroring
    concrete_misses/failure_artifacts."""
    from meridia.evolution.archive import ArchiveEntry
    from meridia.llm.prompt_config import PromptingConfig

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=5,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
    )
    rows = [
        {
            "tic_id": "T1",
            "seed": 1,
            "case": "easy",
            "injected_rp_rs": 0.12,
            "true_period_days": 5.0,
            "recovered_period_days": 5.0,
            "status": "exact",
            "top_score": 42.0,
            "metadata": {"fallback": True},
        },
    ]
    ctx = loop_module._GenerationPromptContext(
        digest="",
        best_entry=entry,
        budget_summary="$0 spent; 0 calls",
        prompting=PromptingConfig(concrete_misses_limit=0),
        selection_q=0.5,
        stage3_rows_by_candidate={5: rows},
    )
    block = loop_module._program_block_for(entry, "Inspiration program", ctx, [], is_parent=False)
    assert "Detector-reported diagnostic metadata" not in block
    assert "FALLBACK" not in block


def test_program_block_for_inspiration_never_shows_concrete_misses():
    """Show-once rule (docs/phase1_plan_draft.md D8): even with rows available and the flag on,
    an inspiration block (is_parent=False) must never render the miss table."""
    from meridia.evolution.archive import ArchiveEntry

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=5,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
    )
    from meridia.llm.prompt_config import PromptingConfig

    ctx = loop_module._GenerationPromptContext(
        digest="",
        best_entry=entry,
        budget_summary="$0 spent; 0 calls",
        prompting=PromptingConfig(concrete_misses_limit=5),
        selection_q=0.5,
        stage3_rows_by_candidate={5: _miss_rows_for()},
    )
    block = loop_module._program_block_for(entry, "Inspiration program", ctx, [], is_parent=False)
    assert "Specific cases this program misses" not in block


def test_program_block_for_parent_with_no_stored_rows_degrades_to_no_section():
    from meridia.evolution.archive import ArchiveEntry

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=5,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
    )
    from meridia.llm.prompt_config import PromptingConfig

    ctx = loop_module._GenerationPromptContext(
        digest="",
        best_entry=entry,
        budget_summary="$0 spent; 0 calls",
        prompting=PromptingConfig(concrete_misses_limit=5),
        selection_q=0.5,
        stage3_rows_by_candidate={},  # nothing stored for candidate_id 5 -- e.g. a legacy row
    )
    block = loop_module._program_block_for(entry, "PARENT program", ctx, [], is_parent=True)
    assert "Specific cases this program misses" not in block


def test_program_block_for_baseline_parent_renders_misses_from_baseline_rows():
    """The baseline cluster's candidate_id is None -- its rows live under key None in
    stage3_rows_by_candidate (baseline_val_rows, per run_evolution)."""
    from meridia.evolution.archive import ArchiveEntry

    baseline_entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=None,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis=None,
        source_code=None,
    )
    from meridia.llm.prompt_config import PromptingConfig

    ctx = loop_module._GenerationPromptContext(
        digest="",
        best_entry=baseline_entry,
        budget_summary="$0 spent; 0 calls",
        prompting=PromptingConfig(concrete_misses_limit=5),
        selection_q=0.5,
        stage3_rows_by_candidate={None: _miss_rows_for()},
    )
    block = loop_module._program_block_for(
        baseline_entry, "PARENT program", ctx, [], is_parent=True
    )
    assert "Specific cases this program misses" in block


def test_program_block_for_concrete_misses_limit_zero_disables_even_with_rows():
    from meridia.evolution.archive import ArchiveEntry

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=5,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="h",
        source_code="DETECTOR = None",
    )
    from meridia.llm.prompt_config import PromptingConfig

    ctx = loop_module._GenerationPromptContext(
        digest="",
        best_entry=entry,
        budget_summary="$0 spent; 0 calls",
        prompting=PromptingConfig(concrete_misses_limit=0),
        selection_q=0.5,
        stage3_rows_by_candidate={5: _miss_rows_for()},
    )
    block = loop_module._program_block_for(entry, "PARENT program", ctx, [], is_parent=True)
    assert "Specific cases this program misses" not in block


# --- Phase 1 PR-1: _GenerationPromptContext / PromptingConfig plumbing ------------------------


def test_prompting_config_rejects_unknown_key():
    from pydantic import ValidationError

    from meridia.llm.prompt_config import PromptingConfig

    with pytest.raises(ValidationError):
        PromptingConfig.model_validate({"not_a_real_field": True})


def test_prompting_config_hash_differs_for_different_configs():
    from meridia.llm.prompt_config import PromptingConfig

    a = loop_module._hash_prompting_config(PromptingConfig())
    b = loop_module._hash_prompting_config(PromptingConfig(concrete_misses_limit=8))
    assert a != b
    assert a == loop_module._hash_prompting_config(PromptingConfig())


def test_prompting_config_hash_round_trips_through_runs(monkeypatch, store, tmp_path):
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    prompting = PromptingConfig(concrete_misses_limit=8)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        prompting_config=prompting,
    )
    run_id = _only_run_id(store)
    row = store._conn.execute(
        "SELECT prompting_config_hash FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    assert row["prompting_config_hash"] == loop_module._hash_prompting_config(prompting)


def test_resume_with_matching_prompting_config_succeeds(monkeypatch, store, tmp_path):
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    prompting = PromptingConfig(concrete_misses_limit=8)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        prompting_config=prompting,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    result = run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        prompting_config=prompting,
        resume=True,
    )
    assert result.generations_run == 2


def test_resume_with_different_prompting_config_raises_config_mismatch(
    monkeypatch, store, tmp_path
):
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        prompting_config=PromptingConfig(concrete_misses_limit=0),
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    with pytest.raises(loop_module.ResumeConfigMismatchError):
        run_evolution(
            generations=1,
            population=1,
            manifest=manifest,
            cache_dir=tmp_path,
            seed=1,
            llm_provider=FakeLLMProvider(),
            store=store,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            prompting_config=PromptingConfig(concrete_misses_limit=8),  # differs
            resume=True,
        )


def test_resume_with_null_stored_prompting_hash_allows_without_raising(
    monkeypatch, store, tmp_path
):
    """A run started before this migration has no prompting_config_hash at all (NULL, not a
    hash of the all-defaults config) -- resuming it must not raise, since its actual prompt
    config is genuinely unknown rather than known-and-different."""
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)
    store._conn.execute("UPDATE runs SET prompting_config_hash = NULL WHERE run_id = ?", (run_id,))
    store._conn.commit()

    result = run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        prompting_config=PromptingConfig(concrete_misses_limit=8),
        resume=True,
    )
    assert result.generations_run == 2


def test_finalize_candidate_result_persists_property_violations_on_fallback_metrics_row(store):
    """Phase 3.2 fix (adversarial review of PR #79): a stage1 property-check rejection returns
    `recall_by_case={}`, so the MAIN per-stage insert_metrics loop in _finalize_candidate_result
    (which iterates funnel_result.recall_by_case) never executes for it -- only the FALLBACK
    branch (`stage_reached not in recall_by_case`) fires. Confirms property_violations is threaded
    through that fallback call, not just the main loop's, or the column stays NULL forever for
    every property rejection."""
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    funnel_result = CandidateFunnelResult(
        stage_reached="stage1",
        passed=False,
        recall_by_case={},
        recall_score=None,
        error="property check failed: constant_score (...)",
        runtime_exceeded=False,
        static_violations=[],
        property_violations=["constant_score"],
    )

    loop_module._finalize_candidate_result(
        candidate_id,
        "code",
        "hyp",
        funnel_result,
        store,
        baseline_val_recall=[],
        log=lambda msg: None,
    )

    row = store._conn.execute(
        "SELECT property_violations FROM candidate_metrics WHERE candidate_id = ?",
        (candidate_id,),
    ).fetchone()
    assert json.loads(row["property_violations"]) == ["constant_score"]


def test_property_check_config_hash_differs_for_different_configs():
    from meridia.evolution.property_checks import PropertyCheckConfig

    a = loop_module._hash_property_check_config(PropertyCheckConfig())
    b = loop_module._hash_property_check_config(PropertyCheckConfig(enabled=True))
    assert a != b
    assert a == loop_module._hash_property_check_config(PropertyCheckConfig())


def test_property_check_config_hash_round_trips_through_runs(monkeypatch, store, tmp_path):
    from meridia.evolution.property_checks import PropertyCheckConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    property_check = PropertyCheckConfig(enabled=True)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        property_check_config=property_check,
    )
    run_id = _only_run_id(store)
    row = store._conn.execute(
        "SELECT property_check_config_hash FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    assert row["property_check_config_hash"] == loop_module._hash_property_check_config(
        property_check
    )


def test_resume_with_matching_property_check_config_succeeds(monkeypatch, store, tmp_path):
    from meridia.evolution.property_checks import PropertyCheckConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    property_check = PropertyCheckConfig(enabled=True)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        property_check_config=property_check,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    result = run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        property_check_config=property_check,
        resume=True,
    )
    assert result.generations_run == 2


def test_resume_with_different_property_check_config_raises_config_mismatch(
    monkeypatch, store, tmp_path
):
    from meridia.evolution.property_checks import PropertyCheckConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        property_check_config=PropertyCheckConfig(enabled=False),
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    with pytest.raises(loop_module.ResumeConfigMismatchError):
        run_evolution(
            generations=1,
            population=1,
            manifest=manifest,
            cache_dir=tmp_path,
            seed=1,
            llm_provider=FakeLLMProvider(),
            store=store,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            property_check_config=PropertyCheckConfig(enabled=True),  # differs
            resume=True,
        )


def test_resume_with_null_stored_property_check_hash_allows_without_raising(
    monkeypatch, store, tmp_path
):
    """A run started before this migration has no property_check_config_hash at all (NULL, not
    a hash of the all-defaults config) -- resuming it must not raise, since its actual
    property-check config is genuinely unknown rather than known-and-different."""
    from meridia.evolution.property_checks import PropertyCheckConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)
    store._conn.execute(
        "UPDATE runs SET property_check_config_hash = NULL WHERE run_id = ?", (run_id,)
    )
    store._conn.commit()

    result = run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        property_check_config=PropertyCheckConfig(enabled=True),
        resume=True,
    )
    assert result.generations_run == 2


def test_reliability_check_runs_once_at_end_of_run_when_enabled(monkeypatch, store, tmp_path):
    """Phase 5.0 (docs/ROADMAP.md): `SelectionConfig.reliability_check_enabled=True` must invoke
    `evaluation/reliability_check.py::run_reliability_check` exactly once, at end-of-run (after
    `store.finish_run`) -- never per-generation, never zero times. Mocks the actual battery/MAST
    call entirely (`loop_module.run_reliability_check`) -- this test performs zero real network
    I/O and asserts only that the hook is wired and invoked with the right arguments."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.0))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(
        max_llm_calls_per_generation=10,
        max_external_spend_usd=1000.0,
        reliability_check_max_seconds=123.0,
    )
    selection_config = SelectionConfig(reliability_check_enabled=True)

    calls = []

    def fake_run_reliability_check(*args, **kwargs):
        calls.append((args, kwargs))
        # None ("no sampleable archive entries") is a valid, cheap return -- this test only cares
        # that the hook fires with the right arguments, not about a real battery result.
        return None

    monkeypatch.setattr(loop_module, "run_reliability_check", fake_run_reliability_check)

    run_evolution(
        generations=2,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        selection_config=selection_config,
    )

    assert len(calls) == 1, "reliability check must run exactly once, not per-generation"
    args, kwargs = calls[0]
    # run_reliability_check(store, scope_key, selection, manifest, cache_dir, seed, q,
    #                        per_star_timeout_seconds, max_wall_clock_seconds,
    #                        star_cache=..., workers=...)
    assert args[0] is store
    assert args[1] == loop_module.scope_key_for(manifest, funnel_config, 1)
    assert args[2] is selection_config
    assert args[3] is manifest
    assert args[4] == tmp_path
    assert args[5] == 1
    assert args[6] == selection_config.q
    assert args[7] == funnel_config.per_star_timeout_seconds
    # The new dedicated budgets field, NOT max_generation_runtime_minutes * 60.0.
    assert args[8] == 123.0
    assert kwargs["workers"] == budgets.max_concurrent_evaluations_per_candidate


def test_reliability_check_disabled_by_default_never_invoked(monkeypatch, store, tmp_path):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.0))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    calls = []
    monkeypatch.setattr(
        loop_module, "run_reliability_check", lambda *a, **kw: calls.append((a, kw))
    )

    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        selection_config=SelectionConfig(reliability_check_enabled=False),
    )
    assert calls == []


def test_resume_rejects_selection_config_changes_including_reliability_check_enabled(
    monkeypatch, store, tmp_path
):
    """Regression (Phase 5.5-B, supersedes a same-named-in-spirit test that documented the
    opposite): `SelectionConfig.reliability_check_enabled`'s own docstring used to claim it was
    "naturally covered by _hash_selection_config's whole-model-dump hash ... for the --resume
    mismatch guard, same as every other field in this class" -- but `run_evolution`'s resume block
    (loop.py) computed `selection_config_hash` and never compared it against anything; only
    population/model/prompting_config_hash/property_check_config_hash were checked against the
    original run. Phase 5.5-B closed this (see `store.py::get_run_config`'s docstring) because the
    new `promotion_reliability_gate_enabled` field makes silently flipping this config mid-run via
    --resume a real promotion-safety gap, not just a stale docstring. This test now proves the
    opposite of its old assertion: flipping `reliability_check_enabled` (or any other
    SelectionConfig field) across a --resume boundary DOES raise ResumeConfigMismatchError."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    original_selection = SelectionConfig(reliability_check_enabled=False)
    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        selection_config=original_selection,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)

    different_selection = SelectionConfig(reliability_check_enabled=True)
    assert loop_module._hash_selection_config(
        different_selection
    ) != loop_module._hash_selection_config(original_selection), (
        "test setup invalid: these two configs must hash differently for the regression to mean "
        "anything"
    )

    monkeypatch.setattr(loop_module, "run_reliability_check", lambda *a, **kw: None)

    with pytest.raises(loop_module.ResumeConfigMismatchError, match="selection_config_hash"):
        run_evolution(
            generations=1,
            population=1,
            manifest=manifest,
            cache_dir=tmp_path,
            seed=1,
            llm_provider=FakeLLMProvider(),
            store=store,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            selection_config=different_selection,
            resume=True,
        )


def test_resume_allows_selection_config_change_when_original_hash_is_null(
    monkeypatch, store, tmp_path
):
    """Phase 5.5-B: a run started before `selection_config_hash` was ever compared on resume (or
    any legacy run predating the column) has NULL for it in the `runs` table -- resuming such a
    run must not retroactively hard-fail; NULL means 'unknown, allow', the same rule already
    applied to `prompting_config_hash`/`property_check_config_hash`."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    original_selection = SelectionConfig(reliability_check_enabled=False)
    run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        selection_config=original_selection,
    )
    run_id = _only_run_id(store)
    _mark_run_unfinished(store, run_id)
    with store._lock:
        store._conn.execute(
            "UPDATE runs SET selection_config_hash = NULL WHERE run_id = ?", (run_id,)
        )
        store._conn.commit()

    monkeypatch.setattr(loop_module, "run_reliability_check", lambda *a, **kw: None)

    different_selection = SelectionConfig(reliability_check_enabled=True)
    result = run_evolution(
        generations=1,
        population=1,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        selection_config=different_selection,
        resume=True,
    )
    assert result.generations_run == 2


def test_every_archived_candidate_gets_a_non_none_pauc(monkeypatch, store):
    """Phase 1.2 (docs/phase1_plan_draft.md section 1.2): candidate_metrics.pauc is now computed
    for EVERY stage3-scored candidate, not just challengers -- covers a non-challenger (score=0.0
    matches the baseline's own signature exactly, so it is not a challenger: fitness 0.0 is not
    strictly greater than the baseline champion's fitness 0.0) alongside two real challengers."""
    _patch_baseline(monkeypatch)

    results = iter(
        [
            _passing_funnel_result(0.0),  # non-challenger: matches baseline's signature
            _passing_funnel_result(0.5),  # challenger
            _passing_funnel_result(0.75),  # challenger, distinct signature
        ]
    )
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: next(results))

    run_evolution(
        generations=1,
        population=3,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=Budgets(
            max_llm_calls_per_generation=10,
            max_external_spend_usd=1000.0,
            max_concurrent_candidates=1,
        ),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    rows = store._conn.execute(
        "SELECT c.status, m.pauc FROM candidates c "
        "JOIN candidate_metrics m ON m.candidate_id = c.id AND m.stage = 'stage3'"
    ).fetchall()
    assert len(rows) == 3
    for row in rows:
        assert row["pauc"] is not None


def test_prompting_config_does_not_affect_scope_key():
    """Regression guard (docs/phase1_plan_draft.md D5): prompt-content dials must never enter
    scope_key_for's inputs -- doing so would silently reset the archive on a prompting-config
    change, repeating the 100->150-star scope-stability mistake this pattern already burned the
    project on once. scope_key_for's signature doesn't accept a PromptingConfig at all, so this
    is true by construction; assert it directly (a future refactor that widens the signature
    should have to consciously break this test, not silently pass it)."""
    import inspect

    params = inspect.signature(loop_module.scope_key_for).parameters
    assert "prompting_config" not in params
    assert "prompting" not in params

    manifest = _manifest()
    funnel_config = FunnelConfig()
    key_a = loop_module.scope_key_for(manifest, funnel_config, seed=1)
    key_b = loop_module.scope_key_for(manifest, funnel_config, seed=1)
    assert key_a == key_b  # same inputs -> same key regardless of any ambient prompting config


def test_property_check_config_does_not_affect_scope_key():
    """Regression guard, same rationale as test_prompting_config_does_not_affect_scope_key: a
    property-check dial change only affects which candidates get admitted past stage1, never the
    signature/fitness universe the archive scope hashes by -- it must not reset the archive on a
    property-check config change. scope_key_for's signature doesn't accept a PropertyCheckConfig
    at all, so this is true by construction; assert it directly."""
    import inspect

    params = inspect.signature(loop_module.scope_key_for).parameters
    assert "property_check_config" not in params

    manifest = _manifest()
    funnel_config = FunnelConfig()
    key_a = loop_module.scope_key_for(manifest, funnel_config, seed=1)
    key_b = loop_module.scope_key_for(manifest, funnel_config, seed=1)
    assert key_a == key_b  # same inputs -> same key regardless of any ambient property-check config


def test_identical_seed_produces_identical_persisted_prompts(monkeypatch, tmp_path):
    """Regression guard for the pre-fan-out _GenerationPromptContext snapshot (Phase 1 D6):
    two independent runs with the same seed/population/generations must persist byte-identical
    llm_calls.prompt_text sequences. This already held on master at
    max_concurrent_candidates=1 (no cross-thread race at concurrency 1) -- it is not a
    before/after proof of the budget_summary race fix, just a regression guard that the fix
    (and everything built on _GenerationPromptContext going forward) must keep passing."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )

    def _run_once(cache_dir: Path) -> list[str]:
        s = EvolutionStore(cache_dir / "evolve.db")
        s.init_schema()
        run_evolution(
            generations=2,
            population=2,
            manifest=manifest,
            cache_dir=cache_dir,
            seed=7,
            llm_provider=FakeLLMProvider(),
            store=s,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
        )
        rows = s._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
        s.close()
        return [r["prompt_text"] for r in rows]

    first = _run_once(tmp_path / "a")
    second = _run_once(tmp_path / "b")
    assert first  # sanity: the fixture actually produced calls
    assert first == second


def test_show_pauc_and_tau_flag_off_matches_pre_phase1_2_prompt_content(monkeypatch, tmp_path):
    """Phase 1.2's `show_pauc_and_tau` defaults to False (`PromptingConfig`) specifically so
    master's prompt content is unaffected until the flag is flipped -- the whole point of a
    default-OFF dial (docs/phase1_plan_draft.md section 1.2's Config subsection). Two runs with
    identical seed/population/generations, one with the flag off (the default) and one with it
    on, must diverge ONLY in the new pAUC/tau content this PR adds (the digest's `pAUC=` token
    and the program block's `Score-contrast pAUC` line) -- with the flag off, NEITHER of those
    tokens may appear anywhere in the persisted prompt text, matching what PR-1 (which had no
    consumer of this flag at all) would have produced for the same fixture. The Fitness-line
    rename ('F(q) -- thresholded weak/moderate recall at own tau_q') is an always-on wording
    change per docs/phase1_plan_review.md section C and is therefore expected in BOTH outputs,
    not part of this diff."""
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )

    def _run_once(cache_dir: Path, prompting: PromptingConfig) -> list[str]:
        s = EvolutionStore(cache_dir / "evolve.db")
        s.init_schema()
        run_evolution(
            generations=2,
            population=2,
            manifest=manifest,
            cache_dir=cache_dir,
            seed=7,
            llm_provider=FakeLLMProvider(),
            store=s,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            prompting_config=prompting,
        )
        rows = s._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
        s.close()
        return [r["prompt_text"] for r in rows]

    flag_off = _run_once(tmp_path / "off", PromptingConfig(show_pauc_and_tau=False))
    flag_on = _run_once(tmp_path / "on", PromptingConfig(show_pauc_and_tau=True))
    assert flag_off  # sanity: the fixture actually produced calls

    for text in flag_off:
        assert "pAUC=" not in text
        assert "Score-contrast pAUC" not in text
        # Always-on wording change (both arms) -- confirms the rename shipped, not gated.
        assert "F(q) -- thresholded weak/moderate recall at own tau_q" in text

    assert any("pAUC=" in text or "Score-contrast pAUC" in text for text in flag_on)


def test_concrete_misses_limit_zero_default_produces_byte_identical_prompt_content(
    monkeypatch, tmp_path
):
    """`PromptingConfig.concrete_misses_limit` defaults to 0 (off) -- populating
    `ctx.stage3_rows_by_candidate` per generation (this PR's plumbing) must not itself perturb
    prompt content when the limit is 0: no 'Specific cases this program misses' text anywhere,
    and the persisted prompt sequence must be byte-identical to a run with no prompting_config at
    all (matching pre-this-PR behavior for the same fixture)."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )

    def _run_once(cache_dir: Path, prompting=None) -> list[str]:
        s = EvolutionStore(cache_dir / "evolve.db")
        s.init_schema()
        run_evolution(
            generations=2,
            population=2,
            manifest=manifest,
            cache_dir=cache_dir,
            seed=7,
            llm_provider=FakeLLMProvider(),
            store=s,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            prompting_config=prompting,
        )
        rows = s._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
        s.close()
        return [r["prompt_text"] for r in rows]

    from meridia.llm.prompt_config import PromptingConfig

    no_config = _run_once(tmp_path / "no_config")
    explicit_off = _run_once(tmp_path / "explicit_off", PromptingConfig(concrete_misses_limit=0))
    assert no_config  # sanity
    assert no_config == explicit_off
    for text in no_config:
        assert "Specific cases this program misses" not in text


def test_concrete_misses_appear_only_under_parent_heading_across_a_live_run(
    monkeypatch, store, tmp_path
):
    """End-to-end: with concrete_misses_limit > 0, a live two-generation run must surface the
    miss table somewhere in a PARENT program block, and never under an Inspiration program
    heading in the same persisted prompt."""
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )

    run_evolution(
        generations=2,
        population=2,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=7,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
        prompting_config=PromptingConfig(concrete_misses_limit=5),
    )

    rows = store._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
    texts = [r["prompt_text"] for r in rows]
    assert any("Specific cases this program misses" in t for t in texts)

    for text in texts:
        if "### Inspiration program" not in text:
            continue
        inspiration_section = text.split("### Inspiration program", 1)[1]
        # The inspiration section runs until the next '### ' heading (PARENT program) or the
        # end of the message -- the miss table must not appear anywhere inside it.
        inspiration_section = inspiration_section.split("### PARENT program")[0]
        assert "Specific cases this program misses" not in inspiration_section


def test_budget_summary_is_computed_once_pre_fan_out(monkeypatch, store, tmp_path):
    """Phase 1.4: no worker thread may call store.total_cost_usd/total_llm_calls_this_generation
    for prompt construction (only BudgetTracker.check_before_llm_call may, for budget-limit
    checks unrelated to prompt text) -- assert instead that the persisted budget-summary line is
    identical across every candidate in a generation and matches the pre-fan-out value the main
    thread computed."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.01))
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=3,
        manifest=manifest,
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=funnel_config,
        pricing=_PRICING,
    )
    rows = store._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
    assert len(rows) == 3
    budget_lines = {
        line
        for r in rows
        for line in r["prompt_text"].splitlines()
        if "calls used this generation" in line
    }
    # Every slot in the (fresh, gen-1) generation started from the same pre-fan-out snapshot --
    # 0 calls/$0 spent at generation start -- regardless of how many of the OTHER concurrently
    # dispatched slots had already completed their own LLM call by the time this one fired.
    assert len(budget_lines) == 1
    assert "0/10 calls used this generation" in next(iter(budget_lines))


def test_archive_digest_tags_gated_entries_and_leaves_clean_ones_untagged(monkeypatch):
    from meridia.evolution.archive import ArchiveEntry

    class _FakeArchive:
        def sampleable(self):
            return [
                ArchiveEntry(
                    archive_id=1,
                    signature="sig-a",
                    candidate_id=172,
                    fitness=0.459,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis="a bad idea",
                    pauc=1.0,
                    pauc_gated_vs_champion_pauc=0.717,
                    pauc_gated=True,
                ),
                ArchiveEntry(
                    archive_id=2,
                    signature="sig-b",
                    candidate_id=5,
                    fitness=0.3,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis="a fine idea",
                ),
            ]

    digest = loop_module._archive_digest(_FakeArchive().sampleable())
    lines = digest.splitlines()
    assert "[pAUC-GATED 100%]" in lines[0]
    assert "candidate 172" in lines[0]
    assert "[pAUC-GATED" not in lines[1]
    assert "candidate 5" in lines[1]
    # Default show_pauc=False -- no pAUC= token, byte-identity with pre-Phase-1.2 digest output.
    assert "pAUC=" not in digest


def test_archive_digest_shows_pauc_token_when_flag_on():
    from meridia.evolution.archive import ArchiveEntry

    class _FakeArchive:
        def sampleable(self):
            return [
                ArchiveEntry(
                    archive_id=1,
                    signature="sig-a",
                    candidate_id=5,
                    fitness=0.3,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis="a fine idea",
                    pauc=0.31,
                ),
            ]

    digest = loop_module._archive_digest(_FakeArchive().sampleable(), show_pauc=True)
    assert "F=0.300 pAUC=0.31" in digest


def test_archive_digest_appends_axis_suffix_when_not_unspecified():
    """Phase 3 (docs/ROADMAP.md 3.1): a specified approach axis gets ' [axis]' appended after the
    digest line's idea text; an unspecified (or None) axis renders exactly as before."""
    from meridia.evolution.archive import ArchiveEntry

    class _FakeArchive:
        def sampleable(self):
            return [
                ArchiveEntry(
                    archive_id=1,
                    signature="sig-a",
                    candidate_id=5,
                    fitness=0.3,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis="a search-focused idea",
                    approach_axis="search",
                ),
                ArchiveEntry(
                    archive_id=2,
                    signature="sig-b",
                    candidate_id=6,
                    fitness=0.2,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis="an unspecified-axis idea",
                    approach_axis="unspecified",
                ),
                ArchiveEntry(
                    archive_id=3,
                    signature="sig-c",
                    candidate_id=7,
                    fitness=0.1,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis="a None-axis idea",
                    approach_axis=None,
                ),
            ]

    digest = loop_module._archive_digest(_FakeArchive().sampleable())
    lines = digest.splitlines()
    assert lines[0].endswith("[search]")
    assert lines[1].endswith("an unspecified-axis idea")
    assert lines[2].endswith("a None-axis idea")


# --- 2.1: contrarian context ----------------------------------------------------------------------


def test_contrarian_context_from_archive_uses_top_hypotheses_in_fitness_order():
    from meridia.evolution.archive import ArchiveEntry

    class _FakeArchive:
        def sampleable(self):
            return [
                ArchiveEntry(
                    archive_id=1,
                    signature="sig-a",
                    candidate_id=5,
                    fitness=0.9,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis="best idea so far, a matched filter.\nmore detail",
                ),
                ArchiveEntry(
                    archive_id=2,
                    signature="sig-b",
                    candidate_id=6,
                    fitness=0.5,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis="second idea, a robust combination rule",
                ),
            ]

    context = loop_module._contrarian_context_from_archive(_FakeArchive())
    assert "best idea so far, a matched filter." in context
    assert "second idea, a robust combination rule" in context
    # Only the first line of a multi-line hypothesis is used.
    assert "more detail" not in context


def test_contrarian_context_from_archive_falls_back_when_no_hypotheses():
    class _FakeArchive:
        def sampleable(self):
            from meridia.evolution.archive import ArchiveEntry

            return [
                ArchiveEntry(
                    archive_id=1,
                    signature="baseline",
                    candidate_id=None,
                    fitness=0.0,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=0,
                    status="baseline",
                    hypothesis=None,
                )
            ]

    context = loop_module._contrarian_context_from_archive(_FakeArchive())
    assert context  # never empty -- direction_for would render nonsensically otherwise
    assert "baseline" in context.lower()


def test_contrarian_context_from_archive_respects_limit():
    from meridia.evolution.archive import ArchiveEntry

    class _FakeArchive:
        def sampleable(self):
            return [
                ArchiveEntry(
                    archive_id=i,
                    signature=f"sig-{i}",
                    candidate_id=i,
                    fitness=1.0 - i * 0.1,
                    threshold=None,
                    recall_weak=None,
                    recall_moderate=None,
                    source_len=10,
                    status="active",
                    hypothesis=f"idea number {i}",
                )
                for i in range(5)
            ]

    context = loop_module._contrarian_context_from_archive(_FakeArchive(), limit=2)
    assert "idea number 0" in context
    assert "idea number 1" in context
    assert "idea number 2" not in context


# --- 1.3: failure_artifacts wiring ---------------------------------------------------------------


def _timeout_rejection() -> CandidateFunnelResult:
    return CandidateFunnelResult(
        stage_reached="stage1",
        passed=False,
        recall_by_case={},
        recall_score=None,
        error="sandbox timed out",
        runtime_exceeded=False,
        static_violations=[],
    )


def test_program_block_for_only_renders_failure_artifacts_when_is_parent():
    """D8 show-once rule: `failure_artifacts` must render for the PARENT block only, never the
    inspiration block -- direct unit test on `_program_block_for`'s `is_parent` gate, independent
    of whatever archive state a full `run_evolution` call would produce."""
    from meridia.evolution.archive import ArchiveEntry
    from meridia.evolution.failure_artifacts import FailureArtifact

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig-a",
        candidate_id=5,
        fitness=0.3,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="an idea",
        source_code="DETECTOR = None",
    )
    artifact = FailureArtifact(
        candidate_id=99,
        generation=1,
        parent_id=5,
        hypothesis="bad idea",
        stage="stage1",
        kind="timeout",
        error="sandbox timed out",
        stderr_tail=None,
        recall_score=None,
    )
    ctx = _make_ctx(best_entry=entry)
    ctx = loop_module._GenerationPromptContext(
        digest=ctx.digest,
        best_entry=ctx.best_entry,
        budget_summary=ctx.budget_summary,
        prompting=ctx.prompting,
        selection_q=ctx.selection_q,
        failure_artifacts_by_parent={5: [artifact]},
    )

    parent_block = loop_module._program_block_for(entry, "PARENT program", ctx, [], is_parent=True)
    inspiration_block = loop_module._program_block_for(
        entry, "Inspiration program", ctx, [], is_parent=False
    )

    assert "Recent failed attempts" in parent_block
    assert "Recent failed attempts" not in inspiration_block


def test_failure_artifacts_appear_in_next_generation_parent_block(monkeypatch, store):
    """A gen-1 candidate rejected with a sandbox timeout (parented by the baseline, so
    `parent_id IS NULL`) must show up as a failure artifact in gen-2's PARENT block, since gen-2's
    only candidate is also parented by the (still-champion) baseline -- same `parent_id` group."""
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _timeout_rejection())

    provider = FakeLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )
    prompting = PromptingConfig(
        failure_artifacts_per_parent=3, failure_artifact_lookback_generations=2
    )

    run_evolution(
        generations=2,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        prompting_config=prompting,
    )

    rows = store._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
    assert len(rows) == 2
    gen1_prompt, gen2_prompt = (r["prompt_text"] for r in rows)
    assert "Recent failed attempts" not in gen1_prompt  # nothing rejected yet at generation 1
    assert "Recent failed attempts" in gen2_prompt
    assert "TIMEOUT at stage1" in gen2_prompt


def test_failure_artifacts_respect_the_lookback_window(monkeypatch, store):
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _timeout_rejection())

    provider = FakeLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=100,
        max_external_spend_usd=1000.0,
        max_concurrent_candidates=1,
    )
    prompting = PromptingConfig(
        failure_artifacts_per_parent=10, failure_artifact_lookback_generations=2
    )

    run_evolution(
        generations=5,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        prompting_config=prompting,
    )

    rows = store._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
    assert len(rows) == 5
    gen5_prompt = rows[4]["prompt_text"]
    # population=1, every candidate parented by the (never-promoted) baseline -> candidate ids are
    # sequential by generation: candidate 1 = gen 1, candidate 4 = gen 4.
    assert "candidate 1 (gen 1)" not in gen5_prompt  # outside [5-2, 5) = [3, 5)
    assert "candidate 4 (gen 4)" in gen5_prompt  # inside the window


def test_failure_artifacts_per_parent_cap_is_respected(monkeypatch, store):
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _timeout_rejection())

    provider = FakeLLMProvider()
    budgets = Budgets(
        max_llm_calls_per_generation=100,
        max_external_spend_usd=1000.0,
        max_concurrent_candidates=1,
    )
    prompting = PromptingConfig(
        failure_artifacts_per_parent=1, failure_artifact_lookback_generations=2
    )

    run_evolution(
        generations=2,
        population=2,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        prompting_config=prompting,
    )

    rows = store._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
    assert len(rows) == 4  # 2 candidates x 2 generations
    gen2_prompts = [rows[2]["prompt_text"], rows[3]["prompt_text"]]
    for prompt in gen2_prompts:
        # Two gen-1 candidates were both rejected (both parented by the baseline), but the cap is
        # 1 per parent -- only one of them may show up in any gen-2 block.
        assert prompt.count("(gen 1)") == 1


def test_failure_artifacts_flag_off_by_default_leaves_persisted_prompt_byte_identical(
    monkeypatch, tmp_path
):
    """`failure_artifacts_per_parent=0` (the default) is a fast-path skip: no store query, and no
    'Recent failed attempts' content in the persisted prompt -- byte-identical to pre-Phase-1.3
    output for the same fixture, even though a real rejection exists to report."""
    from meridia.llm.prompt_config import PromptingConfig

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _timeout_rejection())
    manifest = _manifest()
    funnel_config = FunnelConfig()
    budgets = Budgets(
        max_llm_calls_per_generation=10, max_external_spend_usd=1000.0, max_concurrent_candidates=1
    )

    def _run_once(cache_dir: Path, prompting: PromptingConfig) -> list[str]:
        s = EvolutionStore(cache_dir / "evolve.db")
        s.init_schema()
        run_evolution(
            generations=2,
            population=1,
            manifest=manifest,
            cache_dir=cache_dir,
            seed=7,
            llm_provider=FakeLLMProvider(),
            store=s,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=_PRICING,
            prompting_config=prompting,
        )
        rows = s._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id ASC").fetchall()
        s.close()
        return [r["prompt_text"] for r in rows]

    flag_off = _run_once(tmp_path / "off", PromptingConfig(failure_artifacts_per_parent=0))
    flag_on = _run_once(tmp_path / "on", PromptingConfig(failure_artifacts_per_parent=3))
    assert flag_off  # sanity: the fixture actually produced calls

    for text in flag_off:
        assert "Recent failed attempts" not in text
    assert any("Recent failed attempts" in text for text in flag_on)


# --- 1.5: include_domain_science_block wiring ---------------------------------------------------


def _one_llm_call_prompt_texts(store) -> list[str]:
    rows = store._conn.execute("SELECT prompt_text FROM llm_calls ORDER BY id").fetchall()
    return [r[0] for r in rows]


def test_domain_science_block_off_by_default_leaves_persisted_prompt_byte_identical(
    monkeypatch, store
):
    """Default PromptingConfig (include_domain_science_block=False) must produce a persisted
    system-prompt prefix in `llm_calls.prompt_text` that is exactly `SYSTEM_PROMPT` -- byte
    identical to pre-PR-5 behavior."""
    from meridia.llm.prompts import SYSTEM_PROMPT

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    prompt_texts = _one_llm_call_prompt_texts(store)
    assert prompt_texts
    for prompt_text in prompt_texts:
        assert prompt_text.startswith(SYSTEM_PROMPT + "\n\n")
        assert "Domain notes on TESS" not in prompt_text


def test_include_domain_science_block_true_puts_domain_content_in_persisted_prompt(
    monkeypatch, store
):
    from meridia.llm.prompt_config import PromptingConfig
    from meridia.llm.prompts import DOMAIN_SCIENCE_BLOCK, SYSTEM_PROMPT

    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))

    provider = FakeLLMProvider()
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)

    run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=Path("."),
        seed=1,
        llm_provider=provider,
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        prompting_config=PromptingConfig(include_domain_science_block=True),
    )

    prompt_texts = _one_llm_call_prompt_texts(store)
    assert prompt_texts
    for prompt_text in prompt_texts:
        assert prompt_text.startswith(SYSTEM_PROMPT + "\n" + DOMAIN_SCIENCE_BLOCK + "\n\n")
        assert "Domain notes on TESS" in prompt_text


def test_include_domain_science_block_is_computed_once_per_run_not_per_call():
    """The `_GenerationPromptContext.system_prompt` field is what `_evaluate_one_candidate` reads
    -- confirms it carries the flag-derived content rather than the bare `SYSTEM_PROMPT` import,
    for both settings, without needing a full `run_evolution` invocation."""
    from meridia.evolution.archive import ArchiveEntry
    from meridia.llm.prompt_config import PromptingConfig
    from meridia.llm.prompts import DOMAIN_SCIENCE_BLOCK, SYSTEM_PROMPT, build_system_prompt

    entry = ArchiveEntry(
        archive_id=1,
        signature="sig",
        candidate_id=1,
        fitness=0.1,
        threshold=None,
        recall_weak=None,
        recall_moderate=None,
        source_len=10,
        status="active",
        hypothesis="idea",
    )

    ctx_off = loop_module._GenerationPromptContext(
        digest="",
        best_entry=entry,
        budget_summary="",
        prompting=PromptingConfig(include_domain_science_block=False),
        system_prompt=build_system_prompt(False),
    )
    assert ctx_off.system_prompt == SYSTEM_PROMPT

    ctx_on = loop_module._GenerationPromptContext(
        digest="",
        best_entry=entry,
        budget_summary="",
        prompting=PromptingConfig(include_domain_science_block=True),
        system_prompt=build_system_prompt(True),
    )
    assert DOMAIN_SCIENCE_BLOCK in ctx_on.system_prompt


def test_llm_call_durations_are_persisted_and_cpu_inventory_is_logged(monkeypatch, store, tmp_path):
    """P1-1 instrumentation, end to end. loop.py already measured each LLM call's wall clock for
    its `returned in ...s` log line but threw the number away; the DB had no duration column at
    all, so "how long do calls actually take" was only answerable from Railway deploy logs that
    scroll away -- which is what blocks any evidence-based retune of anthropic_provider.py's
    derived timeout / max_retries. This asserts the measured value reaches `llm_calls`, and that
    the run reports its CPU inventory (os.cpu_count() inside a container can report HOST cores,
    not the plan's vCPU limit, so pool sizing may be silently wrong -- the log line exists to
    make that answerable before anything is changed on the strength of a guess).

    Purely additive: nothing reads either, so neither can affect what is proposed or promoted."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))
    messages = []

    run_evolution(
        generations=1,
        population=2,
        manifest=_manifest(),
        cache_dir=tmp_path,
        seed=7,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=Budgets(
            max_llm_calls_per_generation=10,
            max_external_spend_usd=1000.0,
            max_concurrent_candidates=1,
        ),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        on_progress=messages.append,
    )

    rows = store._conn.execute("SELECT duration_seconds FROM llm_calls").fetchall()
    assert rows, "expected at least one llm_calls row from a live one-generation run"
    for row in rows:
        assert row["duration_seconds"] is not None
        assert row["duration_seconds"] >= 0.0

    assert any("CPU inventory: os.cpu_count()=" in m for m in messages)

    # Same rationale, one step further: MERIDIA_BOOTSTRAP_EXECUTOR and MERIDIA_SHARED_NPZ are
    # performance dials read straight from os.environ by library code, so they appear in NO config
    # file and no config diff. This project runs live A/B gates between two Railway
    # configurations, and docs/phase1_measurement_gate.md's per-arm variable checklist can only
    # compare what the arms actually print. Both default off; a stray setting on one arm would
    # bias that arm's wall clock (MERIDIA_SHARED_NPZ warms the page cache) invisibly.
    dial_lines = [m for m in messages if m.startswith("Performance dials:")]
    assert len(dial_lines) == 1
    assert "MERIDIA_BOOTSTRAP_EXECUTOR=" in dial_lines[0]
    assert "MERIDIA_SHARED_NPZ=" in dial_lines[0]
    assert "default" in dial_lines[0], "an unset dial must be reported as defaulted, not blank"


def test_bootstrap_executor_is_built_once_per_run_not_once_per_generation(
    monkeypatch, store, tmp_path
):
    """The promotion bootstrap's executor is now opened once for the whole run, matching the
    stage3/baseline pool's ExitStack in the same module. Per-generation construction paid full
    ProcessPoolExecutor startup/teardown (fork/spawn, interpreter init, numpy re-import per
    worker) every generation under MERIDIA_BOOTSTRAP_EXECUTOR=process -- the exact cost that
    dial's own docstring flags as "not free on a box that is already saturated".

    Lazily built, so a run whose generations produce no challengers spawns nothing at all; and
    the executor's identity cannot change any result (see _bootstrap_executor's docstring), so
    this is purely a lifecycle assertion."""
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.5))

    constructions = []
    real = loop_module._bootstrap_executor

    def _counting(max_workers):
        constructions.append(max_workers)
        return real(max_workers)

    monkeypatch.setattr(loop_module, "_bootstrap_executor", _counting)

    run_evolution(
        generations=3,
        population=2,
        manifest=_manifest(),
        cache_dir=tmp_path,
        seed=7,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=Budgets(
            max_llm_calls_per_generation=10,
            max_external_spend_usd=1000.0,
            max_concurrent_candidates=1,
        ),
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
    )

    # `== 1`, not `<= 1`: this run does produce challengers in every generation, so exactly one
    # construction is both the correct answer and proof the assertion is not passing vacuously on
    # a run that never reached the bootstrap at all.
    assert len(constructions) == 1, (
        "the bootstrap executor must be built once per run, not once per generation "
        f"(built {len(constructions)} times across 3 generations)"
    )


# ---------------------------------------------------------------------------------------------
# Phase 5.5-B: pre-promotion reliability gate wiring (docs/ROADMAP.md)
# ---------------------------------------------------------------------------------------------


def _run_one_promotable_generation(monkeypatch, store, selection_config, tmp_path):
    _patch_baseline(monkeypatch)
    monkeypatch.setattr(loop_module, "run_funnel", lambda *a, **kw: _passing_funnel_result(0.99))
    budgets = Budgets(max_llm_calls_per_generation=10, max_external_spend_usd=1000.0)
    return run_evolution(
        generations=1,
        population=1,
        manifest=_manifest(),
        cache_dir=tmp_path,
        seed=1,
        llm_provider=FakeLLMProvider(),
        store=store,
        budgets=budgets,
        funnel_config=FunnelConfig(),
        pricing=_PRICING,
        selection_config=selection_config,
    )


def test_promotion_gate_disabled_by_default_never_invoked(monkeypatch, store, tmp_path):
    """SelectionConfig.promotion_reliability_gate_enabled defaults to False -- the gate must not
    even be called, and a real challenger must still be promoted normally."""
    calls = []
    monkeypatch.setattr(
        loop_module,
        "check_promotion_candidate",
        lambda *a, **kw: (
            calls.append(1)
            or PromotionGateResult(
                ran=True,
                passed=False,
                inverted_far=1.0,
                inverted_scrambled_far=1.0,
                n_stars_evaluated=15,
                wall_clock_seconds=0.1,
                infra_error=None,
            )
        ),
    )
    summary = _run_one_promotable_generation(
        monkeypatch, store, SelectionConfig(promotion_reliability_gate_enabled=False), tmp_path
    )
    assert calls == []
    assert summary.champion_history[-1].promoted is True


def test_promotion_gate_veto_blocks_promotion_and_records_failure(monkeypatch, store, tmp_path):
    """A gate that runs and reports a real, over-cap failure must reset `winner` -- the champion
    is NOT promoted this generation, and the winning challenger's `promotion_attempts` row records
    `gate_ran=1, gate_passed=0` with the reported FAR values."""
    monkeypatch.setattr(
        loop_module,
        "check_promotion_candidate",
        lambda *a, **kw: PromotionGateResult(
            ran=True,
            passed=False,
            inverted_far=0.9,
            inverted_scrambled_far=0.9,
            n_stars_evaluated=15,
            wall_clock_seconds=1.23,
            infra_error=None,
        ),
    )
    summary = _run_one_promotable_generation(
        monkeypatch, store, SelectionConfig(promotion_reliability_gate_enabled=True), tmp_path
    )
    assert summary.champion_history[-1].promoted is False

    row = store._conn.execute(
        "SELECT * FROM promotion_attempts ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["gate_ran"] == 1
    assert row["gate_passed"] == 0
    assert row["gate_inverted_far"] == pytest.approx(0.9)
    assert row["gate_inverted_scrambled_far"] == pytest.approx(0.9)
    assert row["promoted"] == 0


def test_promotion_gate_infra_failure_allows_promotion(monkeypatch, store, tmp_path):
    """An infra/inconclusive gate result (passed=None) must NOT veto -- promotion proceeds, and
    the row records `gate_ran=0` with the infra reason, not a false pass."""
    monkeypatch.setattr(
        loop_module,
        "check_promotion_candidate",
        lambda *a, **kw: PromotionGateResult(
            ran=False,
            passed=None,
            inverted_far=None,
            inverted_scrambled_far=None,
            n_stars_evaluated=0,
            wall_clock_seconds=0.5,
            infra_error="MAST unreachable",
        ),
    )
    summary = _run_one_promotable_generation(
        monkeypatch, store, SelectionConfig(promotion_reliability_gate_enabled=True), tmp_path
    )
    assert summary.champion_history[-1].promoted is True

    row = store._conn.execute(
        "SELECT * FROM promotion_attempts ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["gate_ran"] == 0
    assert row["gate_passed"] is None
    assert row["gate_infra_error"] == "MAST unreachable"
    assert row["promoted"] == 1


def test_promotion_gate_skipped_when_racing_already_vetoes(monkeypatch, store, tmp_path):
    """Cost-ordering: the cheaper racing veto runs first, and if it already rejects the winner,
    the more expensive real-data gate must never be invoked at all."""
    calls = []
    monkeypatch.setattr(
        loop_module,
        "resolve_near_tie",
        lambda *a, **kw: RacingResult(
            outcome="cap_exhausted_still_tied",
            bootstrap=None,
            extra_rounds_spent=1,
            champion_rows=[],
            challenger_rows=[],
        ),
    )
    monkeypatch.setattr(
        loop_module,
        "check_promotion_candidate",
        lambda *a, **kw: (
            calls.append(1)
            or PromotionGateResult(
                ran=True,
                passed=True,
                inverted_far=0.0,
                inverted_scrambled_far=0.0,
                n_stars_evaluated=15,
                wall_clock_seconds=0.1,
                infra_error=None,
            )
        ),
    )
    summary = _run_one_promotable_generation(
        monkeypatch,
        store,
        SelectionConfig(promotion_reliability_gate_enabled=True, racing_near_tie_enabled=True),
        tmp_path,
    )
    assert calls == []
    assert summary.champion_history[-1].promoted is False


def test_promotion_gate_crash_at_call_site_does_not_crash_run_and_allows_promotion(
    monkeypatch, store, tmp_path
):
    """Defense in depth: even if `check_promotion_candidate` itself raises (rather than returning
    an infra PromotionGateResult, which is its own contract), the loop.py call site must not
    propagate the exception -- treated the same as an infra failure, promotion proceeds."""

    def _raise(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(loop_module, "check_promotion_candidate", _raise)
    summary = _run_one_promotable_generation(
        monkeypatch, store, SelectionConfig(promotion_reliability_gate_enabled=True), tmp_path
    )
    assert summary.champion_history[-1].promoted is True


def test_promotion_gate_fixes_promoted_column_for_racing_veto_too(monkeypatch, store, tmp_path):
    """Bonus regression (found during Phase 5.5-B's design review): moving the
    `insert_promotion_attempt` call to after both veto stages fixes a pre-existing bug for the
    RACING veto path too -- a candidate racing vetoes must get `promoted=0` in its own row, not a
    stale `promoted=1` from before the veto ran."""
    monkeypatch.setattr(
        loop_module,
        "resolve_near_tie",
        lambda *a, **kw: RacingResult(
            outcome="cap_exhausted_still_tied",
            bootstrap=None,
            extra_rounds_spent=1,
            champion_rows=[],
            challenger_rows=[],
        ),
    )
    summary = _run_one_promotable_generation(
        monkeypatch, store, SelectionConfig(racing_near_tie_enabled=True), tmp_path
    )
    assert summary.champion_history[-1].promoted is False

    row = store._conn.execute(
        "SELECT * FROM promotion_attempts ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["promoted"] == 0

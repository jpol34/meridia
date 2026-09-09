"""Measure sandbox-evaluation throughput under the real funnel path, with NO LLM calls and NO
network -- the measurement instrument for retuning `max_concurrent_candidates` /
`max_concurrent_evaluations_per_candidate` (budgets.yaml lines 14-15 explicitly demand "measure
actual per-eval throughput" before a rented-CPU/500-star run; this script is that measurement).

Runs N concurrent `run_funnel` calls (mirroring evolution/loop.py: one shared
`_PreparedStarCache`, a ThreadPoolExecutor of width N over candidates, and -- 2026-08-23,
persistent-worker-pool work -- a real `CandidateWorkerPool` of width `--evals` constructed per
candidate, exactly as `evolution/loop.py` does, so this script measures the ACTUAL persistent-
subprocess-pool path, not a stand-in) against FIXED embedded candidate sources, so results are
deterministic and free:

- `cheap`: near-instant fixed-period detector -- isolates orchestration/spawn overhead.
- `heavy-bls`: astropy BoxLeastSquares with objective="snr" -- the real expensive workload from
  budgets.yaml's 2026-08-22 history. Compiled Cython/C, does NOT call BLAS: expect zero delta
  from BLAS thread caps; included so the common case is measured honestly.
- `heavy-blas`: a genuine `np.linalg` workload (repeated matmul/SVD) -- the only probe that can
  exhibit the single-threaded-BLAS timeout risk (matmul/svd/lstsq/eig are the commonly
  BLAS-threaded numpy ops; elementwise/reductions are single-threaded regardless). Watch its
  p99 against `per_star_timeout_seconds`.

Reports per run: total evals, wall seconds, evals/sec, per-eval elapsed p50/p90/p99/max,
timeout count, the timeout-proximity histogram (`at_or_above_timeout` / `near_timeout_band` --
the comparison statistic for any change that moves per-item wall clock; see `_run_once`), sum-of-elapsed per candidate (the `max_candidate_runtime_seconds` consumption
proxy -- the budget sums subprocess elapsed, not orchestrator wall time), 1 Hz system CPU%% and
RAM samples (raising the concurrency dials raises the sanctioned RSS ceiling at 512MB/slot --
watch memory, not just CPU), and recall-by-case per stage (the fidelity gate: for cheap /
heavy-bls, before/after recall must be IDENTICAL across a code change -- thread caps must move
timing, never outcomes; for heavy-blas, "identical or explain the diff" is the honest gate,
since BLAS results are not bit-reproducible across thread counts).

Preflight: aborts unless every needed star is already in the download cache -- deterministic
and network-free by construction. Populate the cache with a normal `evolve`/dataset-prepare
run first. Do NOT run this while a live `evolve` run is executing (it would both perturb the
live run and corrupt the measurement).

Usage (repo root):
    .venv/Scripts/python.exe scripts/benchmark_eval_throughput.py \
        --dataset-manifest .cache/meridia/datasets/smoke.json \
        --cache-dir .cache/meridia --candidates 3 --evals 2 --candidate heavy-bls
    # trimmed quick pass: --max-validation-stars 5; full stage3 shape: omit it.

Interpretation note (updated 2026-08-23): evaluations no longer dispatch in lock-step batches --
`--evals` now sizes a real `CandidateWorkerPool` of persistent subprocess workers per candidate,
work-stolen via a plain queue (evolution/funnel.py::_run_stage). A plateau when raising --evals
now reflects actual CPU/IO saturation, not an artificial batch barrier.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time as time_module
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

from meridia.data.cache import CacheManifest
from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.splits import SplitName
from meridia.evolution.funnel import (
    _PreparedStarCache,
    load_funnel_config,
    run_funnel,
)
from meridia.sandbox.pool import CandidateWorkerPool

_CHEAP_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class FixedPeriodDetector:
    name = "bench_cheap"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        candidate = Candidate(
            period_days=3.5, epoch_btjd=float(time[0]), duration_days=0.1,
            depth_ppm=1000.0, score=1.0, rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.0, metadata={},
        )

DETECTOR = FixedPeriodDetector()
"""

_HEAVY_BLS_SOURCE = """
import numpy as np
from astropy.timeseries import BoxLeastSquares
from meridia.detectors.base import Candidate, DetectionResult

class BlsSnrDetector:
    name = "bench_heavy_bls"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        model = BoxLeastSquares(time, flux, dy=flux_err)
        periods = np.linspace(0.5, 15.0, 3000)
        result = model.power(periods, 0.1, objective="snr")
        best = int(np.argmax(result.power))
        candidate = Candidate(
            period_days=float(result.period[best]),
            epoch_btjd=float(result.transit_time[best]),
            duration_days=float(result.duration[best]),
            depth_ppm=float(result.depth[best] * 1e6),
            score=float(result.power[best]), rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.0, metadata={},
        )

DETECTOR = BlsSnrDetector()
"""

_HEAVY_BLAS_SOURCE = """
import numpy as np
from meridia.detectors.base import Candidate, DetectionResult

class LinalgHeavyDetector:
    name = "bench_heavy_blas"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        # Deliberately BLAS-bound: repeated matmul + SVD on a dense matrix built from the flux.
        # Sized to take low single-digit seconds single-threaded on a modern core -- large
        # enough that OpenBLAS would normally parallelize it, small enough to stay well inside
        # per_star_timeout_seconds when it can't.
        rng = np.random.default_rng(0)
        n = 500
        base = np.outer(flux[:n] if len(flux) >= n else np.resize(flux, n), np.ones(n))
        m = base + rng.normal(0.0, 1e-3, size=(n, n))
        acc = m
        for _ in range(3):
            acc = acc @ m.T
            acc /= np.abs(acc).max() + 1e-12
        _u, s, _vt = np.linalg.svd(acc)
        candidate = Candidate(
            period_days=3.5, epoch_btjd=float(time[0]), duration_days=0.1,
            depth_ppm=1000.0, score=float(s[0]), rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.0, metadata={},
        )

DETECTOR = LinalgHeavyDetector()
"""

_SOURCES = {
    "cheap": _CHEAP_SOURCE,
    "heavy-bls": _HEAVY_BLS_SOURCE,
    "heavy-blas": _HEAVY_BLAS_SOURCE,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--funnel-config", type=Path, default=Path("configs/funnel.yaml"))
    parser.add_argument(
        "--candidates",
        type=int,
        default=3,
        help="concurrent run_funnel calls (the max_concurrent_candidates axis)",
    )
    parser.add_argument(
        "--evals",
        type=int,
        default=2,
        help="max_concurrent_evaluations per candidate (the second budgets.yaml axis)",
    )
    parser.add_argument("--candidate", choices=[*_SOURCES, "all"], default="heavy-bls")
    parser.add_argument(
        "--max-validation-stars",
        type=int,
        default=None,
        help="trim the validation split for a quick pass; omit for the full stage3 shape",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--budget-seconds",
        type=float,
        default=9600.0,
        help="per-candidate runtime budget passed to run_funnel (mirror budgets.yaml)",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--json-out", type=Path, default=None, help="also dump the report as JSON")
    return parser.parse_args()


def _preflight_cache(manifest: DatasetManifest, cache_dir: Path) -> None:
    cache = CacheManifest(cache_dir)
    missing = []
    for entry in manifest.stars_in_split(SplitName.DEV, SplitName.VALIDATION):
        local = entry.cache_local_path
        if local and Path(local).exists():
            continue
        sector = entry.resolved_sector if entry.resolved_sector is not None else entry.sector
        found = cache.find(entry.tic_id, sector) if sector is not None else None
        if found is None or not Path(found.local_path).exists():
            missing.append(entry.tic_id)
    if missing:
        raise SystemExit(
            f"ABORT: {len(missing)} star(s) not in the download cache ({missing[:5]}...). "
            "This benchmark is deliberately network-free -- populate the cache with a normal "
            "evolve/dataset run first."
        )


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    ordered = sorted(values)
    q = statistics.quantiles(ordered, n=100, method="inclusive") if len(ordered) > 1 else None

    def pct(p: int) -> float:
        return q[p - 1] if q else ordered[0]

    return {"p50": pct(50), "p90": pct(90), "p99": pct(99), "max": ordered[-1]}


class _SystemSampler:
    """1 Hz system CPU%% + RAM sampler on a daemon thread."""

    def __init__(self) -> None:
        self.cpu: list[float] = []
        self.ram_gb: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        psutil.cpu_percent(None)  # prime
        while not self._stop.wait(1.0):
            self.cpu.append(psutil.cpu_percent(None))
            self.ram_gb.append(psutil.virtual_memory().used / (1024.0**3))

    def __enter__(self) -> _SystemSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def _run_one_candidate_with_pool(
    source: str,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config,
    budget_seconds: float,
    star_cache,
    n_workers: int,
    on_evaluation,
):
    """Mirrors evolution/loop.py's `_evaluate_one_candidate`: one `CandidateWorkerPool` spawned
    per candidate, torn down when this candidate's funnel run finishes. This is what makes this
    script measure the REAL persistent-subprocess-pool path -- `run_funnel` without an explicit
    `pool=` would silently fall back to the thread-based `_InlineSandboxPool` and this benchmark
    would report a number for code that isn't actually what production runs."""
    tmp_dir_root = Path(cache_dir) / "sandbox_tmp" if cache_dir is not None else None
    with CandidateWorkerPool(source, n_workers, tmp_dir_root=tmp_dir_root) as pool:
        return run_funnel(
            source,
            manifest,
            cache_dir,
            seed,
            funnel_config,
            budget_seconds,
            None,  # champion_recall_score: no promotion gate in a benchmark
            star_cache=star_cache,
            on_evaluation=on_evaluation,
            pool=pool,
        )


def _run_once(
    label: str,
    source: str,
    manifest: DatasetManifest,
    args: argparse.Namespace,
    funnel_config,
    timeout_seconds: float,
) -> dict:
    star_cache = _PreparedStarCache()
    events: list = []
    events_lock = threading.Lock()

    def on_evaluation(event) -> None:
        with events_lock:
            events.append(event)

    start = time_module.perf_counter()
    with _SystemSampler() as sampler:
        with ThreadPoolExecutor(max_workers=max(1, args.candidates)) as executor:
            futures = [
                executor.submit(
                    _run_one_candidate_with_pool,
                    source,
                    manifest,
                    args.cache_dir,
                    args.seed,
                    funnel_config,
                    args.budget_seconds,
                    star_cache,
                    max(1, args.evals),
                    on_evaluation,
                )
                for _ in range(max(1, args.candidates))
            ]
            results = [f.result() for f in futures]
    wall = time_module.perf_counter() - start

    elapsed = [e.elapsed_seconds for e in events]
    crashes = [e for e in events if e.status == "crashed"]
    # A "crashed" event whose elapsed reached the per-eval cap is (almost certainly) a timeout;
    # EvaluationEvent doesn't carry a timed_out flag (known, deliberate gap -- see plan notes).
    likely_timeouts = [e for e in crashes if e.elapsed_seconds >= timeout_seconds * 0.98]
    per_candidate_sum = sum(elapsed) / max(1, args.candidates)

    # The timeout-proximity histogram, which is the ACTUAL comparison statistic for any change
    # that moves per-item wall clock. Measured on a real Railway arm: 114 of 10,020 evals sat at
    # exactly per_star_timeout_seconds, and those 114 were that arm's entire crash count -- every
    # "crash" was a wall-clock kill, not candidate code raising. A timed-out item becomes a
    # crashed/not_recovered row that feeds recall_by_case -> F(q) -> pauc -> the promotion
    # bootstrap, and stage 1 is crash_tolerant=False, so one there rejects a candidate outright.
    #
    # So p50/p90 moving is uninteresting; what matters is how many items sit AT or NEAR the cap.
    # `at_or_above_timeout` must not increase across a change under test. `near_timeout_band` is
    # the early-warning population: items close enough that a little more contention pushes them
    # over. Report both, before and after, and record the delta in the PR.
    # NOTE (Phase 3 follow-up, evolution/timeout_scaling.py): this histogram compares every item's
    # elapsed_seconds against ONE flat `timeout_seconds` scalar. That is meaningless once
    # `FunnelConfig.timeout_scaling.enabled` is on, since each star can then have its own effective
    # deadline (see sandbox/pool.py's per-item timeout_resolver) -- "at or above timeout" would need
    # to compare each item's elapsed_seconds against ITS OWN resolved timeout, not this single
    # constant. This script must be reworked to do that per-item comparison BEFORE it can be used to
    # authorize flipping timeout_scaling.enabled on for a real gate -- see timeout_scaling.py's
    # module docstring for the full revisit trigger. Not built as part of shipping the (currently
    # disabled) dial itself.
    band_low = timeout_seconds * 0.75
    at_or_above = [e for e in elapsed if e >= timeout_seconds]
    near_band = [e for e in elapsed if band_low <= e < timeout_seconds]

    report = {
        "label": label,
        "candidates": args.candidates,
        "evals_per_candidate": args.evals,
        "total_evals": len(events),
        "wall_seconds": round(wall, 2),
        "evals_per_sec": round(len(events) / wall, 3) if wall > 0 else 0.0,
        "per_eval_seconds": {k: round(v, 3) for k, v in _percentiles(elapsed).items()},
        "crashed_events": len(crashes),
        "likely_timeouts": len(likely_timeouts),
        "per_star_timeout_seconds": timeout_seconds,
        "at_or_above_timeout": len(at_or_above),
        "near_timeout_band": len(near_band),
        "near_timeout_band_low_seconds": round(band_low, 2),
        "mean_sum_elapsed_per_candidate_seconds": round(per_candidate_sum, 1),
        "cpu_percent_mean": round(statistics.fmean(sampler.cpu), 1) if sampler.cpu else None,
        "cpu_percent_max": max(sampler.cpu) if sampler.cpu else None,
        "ram_gb_max": round(max(sampler.ram_gb), 2) if sampler.ram_gb else None,
        "recall_by_case": [
            {"stage_reached": r.stage_reached, "passed": r.passed, "recall": r.recall_by_case}
            for r in results
        ],
    }
    return report


def main() -> None:
    args = _parse_args()
    manifest = DatasetManifest.load(args.dataset_manifest)
    if args.max_validation_stars is not None:
        validation = manifest.stars_in_split(SplitName.VALIDATION)
        keep = {e.tic_id for e in validation[: args.max_validation_stars]}
        manifest = manifest.model_copy(
            update={
                "entries": [
                    e
                    for e in manifest.entries
                    if e.split != SplitName.VALIDATION or e.tic_id in keep
                ]
            }
        )
    _preflight_cache(manifest, args.cache_dir)
    funnel_config = load_funnel_config(args.funnel_config)

    names = list(_SOURCES) if args.candidate == "all" else [args.candidate]
    reports = []
    for name in names:
        for i in range(max(1, args.repeat)):
            label = f"{name}" + (f"#{i + 1}" if args.repeat > 1 else "")
            print(f"--- running {label} ({args.candidates} candidates x {args.evals} evals) ---")
            report = _run_once(
                label,
                _SOURCES[name],
                manifest,
                args,
                funnel_config,
                funnel_config.per_star_timeout_seconds,
            )
            reports.append(report)
            for key, value in report.items():
                if key != "recall_by_case":
                    print(f"  {key}: {value}")
            print(f"  recall_by_case: {json.dumps(report['recall_by_case'], default=str)}")

    if args.json_out:
        args.json_out.write_text(json.dumps(reports, indent=2, default=str))
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()

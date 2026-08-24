from __future__ import annotations

import contextlib
import time as time_module
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from dataclasses import dataclass

import pandas as pd

from transitforge.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from transitforge.data.download import download_light_curve
from transitforge.data.splits import SplitName
from transitforge.detectors.base import TransitDetector
from transitforge.evaluation.benchmark import DEFAULT_CASES, BenchmarkCase, run_benchmark
from transitforge.injection.sampling import (
    GRAZING_RP_RS,
    sample_base_params,
    sample_grazing_impact_param,
)
from transitforge.preprocessing.clean import clean_light_curve


class _RuntimeTrackingDetector:
    """Wraps a TransitDetector and accumulates the `runtime_seconds` each `DetectionResult`
    already reports, without modifying the wrapped detector or `run_benchmark`."""

    def __init__(self, inner: TransitDetector) -> None:
        self._inner = inner
        self.name = inner.name
        self.version = inner.version
        self.total_runtime_seconds = 0.0

    def detect(self, time, flux, flux_err=None):
        result = self._inner.detect(time, flux, flux_err)
        self.total_runtime_seconds += result.runtime_seconds
        return result


@dataclass
class StarBenchmarkOutcome:
    tic_id: str
    sector: int | None
    split: SplitName
    per_case: pd.DataFrame | None
    detector_runtime_seconds: float
    star_wall_seconds: float
    preprocessing_version: str | None
    error: str | None = None


def _benchmark_one_star(
    entry: DatasetStarEntry,
    cache_dir,
    detector: TransitDetector,
    seed: int,
    cases: tuple[BenchmarkCase, ...],
    include_grazing: bool = False,
) -> StarBenchmarkOutcome:
    """One star's worth of `run_baseline_benchmark` -- module-level (not a closure) so it stays
    picklable for `ProcessPoolExecutor`. Identical logic to the former inline loop body; per-star
    failures are caught and recorded rather than aborting the whole run.

    `include_grazing`: append a per-star "grazing" case (high impact parameter, b in [0.8, 0.95])
    built from this star's own sampled period/a_rs via `sample_grazing_impact_param`, when that
    star's geometry admits a valid one (see that function's docstring for when it can't). Not part
    of `cases`/`DEFAULT_CASES` because the case's impact parameter is per-star, not a static value
    known ahead of time."""
    star_start = time_module.perf_counter()
    try:
        lc, _cache_entry = download_light_curve(
            entry.tic_id, cache_dir, sector=entry.resolved_sector or entry.sector
        )
        time, flux, flux_err, report = clean_light_curve(lc)
        base_params = sample_base_params(entry.tic_id, time, seed)

        star_cases = cases
        if include_grazing:
            grazing_b = sample_grazing_impact_param(
                entry.tic_id, seed, base_params.period_days, base_params.a_rs
            )
            if grazing_b is not None:
                star_cases = (
                    *cases,
                    BenchmarkCase("grazing", rp_rs=GRAZING_RP_RS, impact_param=grazing_b),
                )

        tracking_detector = _RuntimeTrackingDetector(detector)
        bench_df = run_benchmark(
            time, flux, flux_err, base_params, tracking_detector, cases=star_cases
        )
        bench_df = bench_df.copy()
        bench_df.insert(0, "tic_id", entry.tic_id)
        bench_df.insert(1, "sector", entry.resolved_sector)
        bench_df.insert(2, "split", entry.split.value)

        return StarBenchmarkOutcome(
            tic_id=entry.tic_id,
            sector=entry.resolved_sector,
            split=entry.split,
            per_case=bench_df,
            detector_runtime_seconds=tracking_detector.total_runtime_seconds,
            star_wall_seconds=time_module.perf_counter() - star_start,
            preprocessing_version=report.version,
        )
    except Exception as exc:  # per-star isolation, same rationale as prepare_dataset
        return StarBenchmarkOutcome(
            tic_id=entry.tic_id,
            sector=entry.resolved_sector,
            split=entry.split,
            per_case=None,
            detector_runtime_seconds=0.0,
            star_wall_seconds=time_module.perf_counter() - star_start,
            preprocessing_version=None,
            error=str(exc),
        )


def run_baseline_benchmark(
    manifest: DatasetManifest,
    cache_dir,
    detector: TransitDetector,
    seed: int,
    splits: tuple[SplitName, ...] = (SplitName.DEV, SplitName.VALIDATION),
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
    max_workers: int = 1,
    executor: ProcessPoolExecutor | None = None,
    include_grazing: bool = False,
) -> tuple[pd.DataFrame, list[StarBenchmarkOutcome]]:
    """Run `detector` across every star in `manifest` belonging to `splits`, reusing the
    existing per-star `download_light_curve` (cache hit, no network by this point) +
    `clean_light_curve` + `sample_base_params` + `run_benchmark` (unmodified). Per-star
    failures are caught and recorded rather than aborting the whole run.

    `max_workers` (default 1, i.e. the original serial loop): each star's work is independent
    (download is disk-cached separately, and unlike `funnel.py`'s per-candidate path this
    function never touches the in-process `_PreparedStarCache`), so `max_workers > 1` fans stars
    out across a `ProcessPoolExecutor` -- processes, not threads, since the detector's work here
    is CPU-bound (BLS/TLS-like scans release no GIL). Results are collected in `star_entries`
    order (not as-completed), so `combined_df`'s row order -- and hence anything downstream that
    treats it positionally -- is unaffected by worker scheduling or timing.

    `executor`: an already-open `ProcessPoolExecutor` to submit work to instead of opening (and
    tearing down) a new one for this call -- lets a caller looping over multiple seeds (e.g.
    `stage3_rows_for_trusted_detector`) reuse one pool across the whole loop rather than paying
    process-startup cost per seed. Ignored when `max_workers <= 1`.

    `include_grazing`: see `_benchmark_one_star`. Opt-in and off by default -- does not change
    `cases`/`DEFAULT_CASES` or the behavior/cost of any existing caller."""
    star_entries = manifest.stars_in_split(*splits)

    if max_workers <= 1 or len(star_entries) <= 1:
        outcomes = [
            _benchmark_one_star(entry, cache_dir, detector, seed, cases, include_grazing)
            for entry in star_entries
        ]
    else:
        with contextlib.ExitStack() as stack:
            pool = executor or stack.enter_context(ProcessPoolExecutor(max_workers=max_workers))
            futures = [
                pool.submit(
                    _benchmark_one_star, entry, cache_dir, detector, seed, cases, include_grazing
                )
                for entry in star_entries
            ]
            outcomes = []
            for entry, future in zip(star_entries, futures, strict=False):
                try:
                    outcomes.append(future.result())
                except BrokenExecutor as exc:
                    # A worker process died outright (crash/OOM-kill) rather than raising inside
                    # _benchmark_one_star's own try/except -- isolate it like any other per-star
                    # failure instead of losing every remaining result in the batch.
                    outcomes.append(
                        StarBenchmarkOutcome(
                            tic_id=entry.tic_id,
                            sector=entry.resolved_sector,
                            split=entry.split,
                            per_case=None,
                            detector_runtime_seconds=0.0,
                            star_wall_seconds=0.0,
                            preprocessing_version=None,
                            error=f"worker process failed: {exc}",
                        )
                    )

    combined_rows = [o.per_case for o in outcomes if o.per_case is not None]

    combined_df = (
        pd.concat(combined_rows, ignore_index=True)
        if combined_rows
        else pd.DataFrame(
            columns=[
                "tic_id",
                "sector",
                "split",
                "case",
                "injected_rp_rs",
                "true_period_days",
                "recovered_period_days",
                "status",
                "top_score",
            ]
        )
    )
    return combined_df, outcomes


def recall_by_case(combined_df: pd.DataFrame) -> pd.DataFrame:
    """Recall (fraction exact+harmonic) per difficulty case, excluding the no-injection
    control (true_period_days is null for control rows)."""
    non_control = combined_df[combined_df["true_period_days"].notna()]
    if non_control.empty:
        return pd.DataFrame(columns=["case", "n", "recall", "exact_recall"])

    rows = []
    for case, group in non_control.groupby("case", sort=False):
        n = len(group)
        recovered = group["status"].isin(["exact", "harmonic"]).sum()
        exact = (group["status"] == "exact").sum()
        rows.append(
            {
                "case": case,
                "n": n,
                "recall": recovered / n,
                "exact_recall": exact / n,
            }
        )
    return pd.DataFrame(rows)


def compute_throughput(
    outcomes: list[StarBenchmarkOutcome],
    n_cases: int,
    wall_seconds: float,
) -> dict:
    successful = [o for o in outcomes if o.error is None]
    n_success = len(successful)
    evaluations = n_success * n_cases

    detector_seconds = sum(o.detector_runtime_seconds for o in successful)

    return {
        "n_stars_success": n_success,
        "n_stars_failed": len(outcomes) - n_success,
        "n_cases_per_star": n_cases,
        "evaluations": evaluations,
        "wall_seconds": wall_seconds,
        "detector_seconds": detector_seconds,
        "end_to_end_evals_per_hour": (evaluations / wall_seconds * 3600.0)
        if wall_seconds > 0
        else 0.0,
        "detector_only_evals_per_hour": (evaluations / detector_seconds * 3600.0)
        if detector_seconds > 0
        else 0.0,
    }

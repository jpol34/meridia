from __future__ import annotations

import time as time_module
from dataclasses import dataclass

import pandas as pd

from transitforge.data.dataset_manifest import DatasetManifest
from transitforge.data.download import download_light_curve
from transitforge.data.splits import SplitName
from transitforge.detectors.base import TransitDetector
from transitforge.evaluation.benchmark import DEFAULT_CASES, BenchmarkCase, run_benchmark
from transitforge.injection.sampling import sample_base_params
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


def run_baseline_benchmark(
    manifest: DatasetManifest,
    cache_dir,
    detector: TransitDetector,
    seed: int,
    splits: tuple[SplitName, ...] = (SplitName.DEV, SplitName.VALIDATION),
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
) -> tuple[pd.DataFrame, list[StarBenchmarkOutcome]]:
    """Run `detector` across every star in `manifest` belonging to `splits`, reusing the
    existing per-star `download_light_curve` (cache hit, no network by this point) +
    `clean_light_curve` + `sample_base_params` + `run_benchmark` (unmodified). Per-star
    failures are caught and recorded rather than aborting the whole run."""
    star_entries = manifest.stars_in_split(*splits)

    outcomes: list[StarBenchmarkOutcome] = []
    combined_rows: list[pd.DataFrame] = []

    for entry in star_entries:
        star_start = time_module.perf_counter()
        try:
            lc, _cache_entry = download_light_curve(entry.tic_id, cache_dir, sector=entry.sector)
            time, flux, flux_err, report = clean_light_curve(lc)
            base_params = sample_base_params(entry.tic_id, time, seed)

            tracking_detector = _RuntimeTrackingDetector(detector)
            bench_df = run_benchmark(
                time, flux, flux_err, base_params, tracking_detector, cases=cases
            )
            bench_df = bench_df.copy()
            bench_df.insert(0, "tic_id", entry.tic_id)
            bench_df.insert(1, "sector", entry.resolved_sector)
            bench_df.insert(2, "split", entry.split.value)

            detector_runtime_seconds = tracking_detector.total_runtime_seconds
            star_wall_seconds = time_module.perf_counter() - star_start

            outcomes.append(
                StarBenchmarkOutcome(
                    tic_id=entry.tic_id,
                    sector=entry.resolved_sector,
                    split=entry.split,
                    per_case=bench_df,
                    detector_runtime_seconds=detector_runtime_seconds,
                    star_wall_seconds=star_wall_seconds,
                    preprocessing_version=report.version,
                )
            )
            combined_rows.append(bench_df)
        except Exception as exc:  # per-star isolation, same rationale as prepare_dataset
            star_wall_seconds = time_module.perf_counter() - star_start
            outcomes.append(
                StarBenchmarkOutcome(
                    tic_id=entry.tic_id,
                    sector=entry.resolved_sector,
                    split=entry.split,
                    per_case=None,
                    detector_runtime_seconds=0.0,
                    star_wall_seconds=star_wall_seconds,
                    preprocessing_version=None,
                    error=str(exc),
                )
            )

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

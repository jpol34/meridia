from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import json
import os
import signal
import time
from pathlib import Path

import httpx
import matplotlib.pyplot as plt
import typer
import yaml
from dotenv import load_dotenv

load_dotenv()

from meridia.data.dataset_config import load_dataset_config
from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.download import DownloadError, NoDataFoundError, download_light_curve
from meridia.data.prepare import prepare_dataset
from meridia.data.splits import SplitName, SplitRatios
from meridia.detectors.baseline.bls import BLSDetector
from meridia.evaluation.baseline_benchmark import (
    StarBenchmarkOutcome,
    compute_throughput,
    recall_by_case,
    run_baseline_benchmark,
)
from meridia.evaluation.benchmark import DEFAULT_CASES, run_benchmark
from meridia.evaluation.recovery import classify_recovery
from meridia.evolution.archive import SelectionConfig, load_selection_config
from meridia.evolution.budgets import load_budgets
from meridia.evolution.funnel import load_funnel_config
from meridia.evolution.loop import (
    ResumeConfigMismatchError,
    ResumeTargetNotFoundError,
    RunAlreadyInProgressError,
    run_evolution,
    scope_key_for,
)
from meridia.evolution.property_checks import PropertyCheckConfig, load_property_check_config
from meridia.evolution.store import EvolutionStore
from meridia.injection.inject import InjectionParams, inject_transit
from meridia.llm.anthropic_provider import AnthropicProvider, MissingAPIKeyError
from meridia.llm.prompt_config import PromptingConfig, load_prompting_config
from meridia.preprocessing.clean import clean_light_curve
from meridia.sandbox.runner import kill_all_active_sandboxes
from meridia.utils.timing import Timer

app = typer.Typer(help="Meridia: LLM-driven exoplanet transit detector discovery.")


def _safe_echo(msg: str, err: bool = False) -> None:
    """Best-effort typer.echo -- long-running commands (replay-candidate, carry-over-archive) have
    hit `ValueError: I/O operation on closed file` from a plain typer.echo call more than once
    this session, at multiple call sites, under a long-running redirected/background process on
    Windows. A transient stdout write failure must never abort a command that's otherwise done
    real, possibly expensive work -- same non-fatal philosophy as evolve's on_progress (loop.py,
    PR #56). Use this instead of `typer.echo` (or a `lambda m: typer.echo(m)` log callback) in any
    command that may run long."""
    try:
        typer.echo(msg, err=err)
    except Exception:
        pass


def _resolved_source_info() -> str:
    """One line identifying exactly which on-disk copy of meridia's source actually loaded
    for this invocation, and what git commit it's at -- printed at CLI startup so a launch from
    the "wrong" working directory (e.g. a git worktree) silently running a DIFFERENT checkout's
    possibly-stale code is visible immediately, not only discoverable later by cross-referencing
    persisted DB totals against what the intended code should have computed.

    This exact failure mode burned real API budget once (2026-08-23): `evolve` was launched from
    a worktree via `python -m meridia.cli.main` with no explicit `PYTHONPATH` override, so
    Python's `-m` module resolution picked up the venv's editable-installed package -- which
    points at the MAIN checkout's `src`, not the worktree's, regardless of the process's cwd. The
    main checkout's local `master` branch was 2 commits behind at the time and still had the
    unscoped `total_cost_usd()`/`total_llm_calls()` bug this project's own run_id-scoping fix
    (PR #32) was meant to close, so the run's budget enforcement silently summed spend across
    every run sharing the DB instead of just its own, and stopped roughly 7x too early. Always
    set `PYTHONPATH` to the intended checkout's `src` directory explicitly when running any
    `meridia` CLI command from a worktree -- this diagnostic exists to catch it immediately
    if that's ever forgotten again, instead of silently mis-tracking a live run's budget."""
    import subprocess

    import meridia

    pkg_root = Path(meridia.__file__).resolve().parents[2]
    commit = "unknown (not a git checkout, or git unavailable)"
    try:
        result = subprocess.run(
            ["git", "-C", str(pkg_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            commit = result.stdout.strip()
    except Exception:  # noqa: BLE001 -- diagnostic only, must never block a real command
        pass
    return f"[env] meridia loaded from {pkg_root} @ {commit}"


@app.callback()
def _startup_diagnostic() -> None:
    """Runs before every subcommand (Typer's app-level callback) -- see
    `_resolved_source_info`'s docstring for why this exists."""
    typer.echo(_resolved_source_info(), err=True)


def _sigint_handler(signum, frame) -> None:
    """Ctrl-C (2026-08-23 investigation): `evolve`'s worker threads spend most of their time
    blocked inside `proc.communicate(timeout=...)` (sandbox/runner.py) -- a native wait that only
    unblocks when the subprocess exits or its own multi-second/minute timeout expires. Python only
    delivers SIGINT/KeyboardInterrupt to the MAIN thread, so a plain `except KeyboardInterrupt`
    does nothing for those blocked workers: the main thread raises promptly, but then hangs
    waiting for `ThreadPoolExecutor.shutdown(wait=True)` to join threads that won't unblock until
    their own timeout -- Ctrl-C looks like it did nothing (or takes minutes), and it's easy to
    conclude the process is dead and start a second one on top of it (exactly what happened this
    session, landing two `evolve` instances racing the same run/DB).

    Killing every in-flight sandbox subprocess HERE, synchronously, in the handler itself --
    before letting the default KeyboardInterrupt behavior run -- unblocks every worker thread's
    `communicate()` immediately, so shutdown/join and the normal lock-release cleanup in
    `evolution/loop.py::_run_lock` complete right away instead of waiting out timeouts."""
    kill_all_active_sandboxes()
    signal.default_int_handler(signum, frame)


@app.command()
def demo(
    tic_id: str = typer.Option("261136679", help="TIC ID for the target star (default: Pi Mensae)"),
    sector: int = typer.Option(1, help="TESS sector to use"),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    output_dir: Path = typer.Option(Path("output/demo"), help="Where to write plots"),
    seed: int = typer.Option(42, help="Injection seed"),
    render_3d: bool = typer.Option(
        False, "--render-3d", help="Also render a 3D transit visualization via Shimryn"
    ),
    render_style: str = typer.Option(
        "sphere",
        "--render-style",
        help=(
            "Which --render-3d style(s) to produce: 'sphere' (literal orbit render, "
            "default), 'organic' (tsubuyakiProcessing-style particle art, faithful "
            "port), 'organic-data' (same, with the shape driven by transit geometry), "
            "or 'all' (every style, for comparison)."
        ),
    ),
) -> None:
    """Download real TESS data, inject a synthetic transit, run BLS, report
    recovery, run a small injection/recovery benchmark, and print timing
    stats."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with Timer() as timer:
        typer.echo(f"Downloading TIC {tic_id} sector {sector} ...")
        try:
            lc, entry = download_light_curve(tic_id, cache_dir, sector=sector)
        except (NoDataFoundError, DownloadError) as exc:
            typer.echo(f"Failed to fetch light curve: {exc}", err=True)
            raise typer.Exit(code=1) from None

        typer.echo(f"Downloaded and cached: {entry.local_path}")

        typer.echo("Cleaning light curve ...")
        time, flux, flux_err, report = clean_light_curve(lc)
        typer.echo(
            f"  {report.n_points_in} -> {report.n_points_out} points "
            f"(nan/quality removed={report.n_nan_removed}, sigma-clipped={report.n_sigma_clipped})"
        )

        base_params = InjectionParams(
            period_days=3.5,
            rp_rs=0.1,
            t0_btjd=float(time[0]) + 0.5,
            inclination_deg=89.0,
            a_rs=10.0,
            seed=seed,
        )
        typer.echo(f"Injecting synthetic transit: {base_params}")
        injected_flux = inject_transit(time, flux, base_params)

        plot_path = output_dir / "before_after_injection.png"
        _plot_before_after(time, flux, injected_flux, plot_path)
        typer.echo(f"Saved before/after plot: {plot_path}")

        if render_3d:
            _render_3d_demo(time, injected_flux, base_params, output_dir, render_style)

        typer.echo("Running BLS baseline detector ...")
        detector = BLSDetector()
        result = detector.detect(time, injected_flux, flux_err)

        top = result.candidates[0] if result.candidates else None
        if top is None:
            typer.echo("No candidates found.")
        else:
            status = classify_recovery(base_params.period_days, top.period_days)
            typer.echo(
                f"True period: {base_params.period_days:.4f} d | "
                f"Recovered: {top.period_days:.4f} d | status={status.value} | "
                f"score={top.score:.3f}"
            )
            typer.echo("Top candidates:")
            for c in result.candidates:
                typer.echo(
                    f"  rank={c.rank} period={c.period_days:.4f}d "
                    f"epoch={c.epoch_btjd:.4f} duration={c.duration_days:.4f}d "
                    f"depth={c.depth_ppm:.1f}ppm score={c.score:.3f}"
                )

        typer.echo("Running injection/recovery benchmark ...")
        bench_df = run_benchmark(time, flux, flux_err, base_params, detector)
        typer.echo(bench_df.to_string(index=False))

        recoverable = bench_df[bench_df["case"] != "control"]
        n_recovered = recoverable["status"].isin(["exact", "harmonic"]).sum()
        typer.echo(
            f"Recall (exact+harmonic) on non-control cases: {n_recovered}/{len(recoverable)}"
        )

    stats = timer.stats
    typer.echo(
        f"Run stats: wall={stats.wall_seconds:.2f}s cpu={stats.cpu_seconds:.2f}s "
        f"peak_memory={stats.peak_memory_mb:.1f}MB"
        if stats.peak_memory_mb is not None
        else f"Run stats: wall={stats.wall_seconds:.2f}s cpu={stats.cpu_seconds:.2f}s peak_memory=unavailable"
    )


@app.command(name="prepare-data")
def prepare_data(
    dataset_config: Path = typer.Option(
        Path("configs/smoke_dataset.yaml"), help="Dataset config YAML"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    output_manifest: Path | None = typer.Option(
        None,
        help="Override dataset manifest output path (default: <cache_dir>/datasets/<name>.json)",
    ),
    seed: int = typer.Option(42, help="Deterministic seed for split assignment"),
    dev_ratio: float = typer.Option(0.5, help="Fraction of stars assigned to the dev split"),
    validation_ratio: float = typer.Option(0.25, help="Fraction assigned to the validation split"),
    holdout_ratio: float = typer.Option(0.25, help="Fraction assigned to the sealed holdout split"),
) -> None:
    """Download/cache every star in a dataset config and assign deterministic
    dev/validation/holdout splits by TIC ID."""
    config = load_dataset_config(dataset_config)
    ratios = SplitRatios(dev=dev_ratio, validation=validation_ratio, holdout=holdout_ratio)

    typer.echo(f"Preparing dataset '{config.name}' ({len(config.stars)} configured stars) ...")
    manifest = prepare_dataset(config, cache_dir, seed, ratios, config_path=str(dataset_config))

    n_ok = sum(1 for e in manifest.entries if e.status == "ok")
    n_failed = len(manifest.entries) - n_ok
    for entry in manifest.entries:
        if entry.status == "ok":
            typer.echo(
                f"  OK     TIC {entry.tic_id} sector={entry.resolved_sector} split={entry.split.value}"
            )
        else:
            typer.echo(f"  FAILED TIC {entry.tic_id}: {entry.error}", err=True)

    split_counts = {s.value: 0 for s in SplitName}
    for entry in manifest.entries:
        if entry.split is not None:
            split_counts[entry.split.value] += 1
    typer.echo(f"Summary: {n_ok} ok, {n_failed} failed. Splits: {split_counts}")

    out_path = output_manifest or (cache_dir / "datasets" / f"{config.name}.json")
    manifest.save(out_path)
    typer.echo(f"Wrote dataset manifest: {out_path}")


@app.command(name="benchmark-baseline")
def benchmark_baseline(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    output_dir: Path = typer.Option(
        Path("output/benchmark_baseline"), help="Where to write results"
    ),
    split: list[SplitName] = typer.Option(
        [SplitName.DEV, SplitName.VALIDATION],
        "--split",
        help="Repeatable. Defaults to dev+validation. Holdout requires --allow-holdout.",
    ),
    allow_holdout: bool = typer.Option(
        False,
        help="Required to include the holdout split (safety gate against accidental leakage).",
    ),
    seed: int = typer.Option(42, help="Injection-parameter sampling seed"),
) -> None:
    """Run the BLS baseline across a prepared dataset, produce reproducible
    metrics/plots, and record detector throughput."""
    if SplitName.HOLDOUT in split and not allow_holdout:
        typer.echo("Refusing to include the holdout split without --allow-holdout.", err=True)
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = DatasetManifest.load(dataset_manifest)
    detector = BLSDetector()

    typer.echo(
        f"Running baseline benchmark on dataset '{manifest.dataset_name}', "
        f"splits={[s.value for s in split]} ..."
    )

    with Timer() as timer:
        combined_df, outcomes = run_baseline_benchmark(
            manifest, cache_dir, detector, seed, splits=tuple(split), cases=DEFAULT_CASES
        )
    stats = timer.stats

    recall_df = recall_by_case(combined_df)
    throughput = compute_throughput(
        outcomes, n_cases=len(DEFAULT_CASES), wall_seconds=stats.wall_seconds
    )

    typer.echo("Recall by difficulty case:")
    typer.echo(recall_df.to_string(index=False))
    typer.echo(
        f"Stars: {throughput['n_stars_success']} ok, {throughput['n_stars_failed']} failed. "
        f"Evaluations: {throughput['evaluations']}. "
        f"Throughput: {throughput['end_to_end_evals_per_hour']:.1f} evals/hr end-to-end, "
        f"{throughput['detector_only_evals_per_hour']:.1f} evals/hr detector-only."
    )
    # Roadmap 6.0.4: the recall table above is a mixed-N aggregate, not a few-transit completeness
    # estimate. Printed in the real output, not just in --help.
    from meridia.evaluation.completeness_regimes import BENCHMARK_REGIME_CAVEAT

    typer.echo("")
    typer.echo(BENCHMARK_REGIME_CAVEAT)

    csv_path = output_dir / "benchmark_results.csv"
    combined_df.to_csv(csv_path, index=False)
    typer.echo(f"Wrote results: {csv_path}")

    recall_plot_path = output_dir / "recall_by_case.png"
    _plot_recall_by_case(recall_df, recall_plot_path)

    runtime_plot_path = output_dir / "runtime_distribution.png"
    _plot_runtime_distribution(outcomes, runtime_plot_path)

    summary = {
        "dataset_name": manifest.dataset_name,
        "seed": seed,
        "splits": [s.value for s in split],
        "n_stars_success": throughput["n_stars_success"],
        "n_stars_failed": throughput["n_stars_failed"],
        "failed_tic_ids": [o.tic_id for o in outcomes if o.error is not None],
        "recall_by_case": recall_df.to_dict(orient="records"),
        "throughput": throughput,
        "wall_seconds": stats.wall_seconds,
        "cpu_seconds": stats.cpu_seconds,
        "peak_memory_mb": stats.peak_memory_mb,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    typer.echo(f"Wrote summary: {summary_path}")


@app.command(name="evolve")
def evolve(
    generations: int = typer.Option(3, help="Number of generations to run"),
    population: int = typer.Option(3, help="Candidates proposed per generation"),
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    model: str = typer.Option("claude-sonnet-5", help="Anthropic model name"),
    budgets_config: Path = typer.Option(Path("configs/budgets.yaml"), help="Budget limits YAML"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"), "--funnel-config", help="Staged funnel config YAML"
    ),
    pricing_config: Path = typer.Option(Path("configs/llm_pricing.yaml"), help="LLM pricing YAML"),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    prompting_config_path: Path = typer.Option(
        Path("configs/prompting.yaml"),
        "--prompting-config",
        help="Phase 1 prompt-content dials YAML (llm/prompt_config.py::PromptingConfig)",
    ),
    property_check_config_path: Path = typer.Option(
        Path("configs/property_checks.yaml"),
        "--property-check-config",
        help="Phase 3.2 stage1 property/invariant-check dials YAML "
        "(evolution/property_checks.py::PropertyCheckConfig)",
    ),
    seed: int = typer.Option(42, help="Injection-parameter sampling seed"),
    output_dir: Path = typer.Option(Path("output/evolve"), help="Where to write the run summary"),
    fresh_start: bool = typer.Option(
        False,
        "--fresh-start",
        help=(
            "Ignore any champion or baseline-benchmark result cached in evolve.db from a prior "
            "invocation sharing this --cache-dir; start generation 0 from the raw BLS baseline "
            "and recompute it, exactly like every invocation did before this flag existed."
        ),
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help=(
            "Continue the most recent unfinished `evolve` run (same manifest/seed/funnel-config "
            "scope) under its ORIGINAL run_id and generation counter, instead of starting a new "
            "run. `generations` still means 'how many to run this invocation' -- under --resume "
            "that's how many MORE beyond the run's last completed generation. Fails with a clear "
            "error (not a silent fresh run) if no matching unfinished run exists, or if it "
            "conflicts with --fresh-start."
        ),
    ),
    no_carry_over: bool = typer.Option(
        False,
        "--no-carry-over",
        help=(
            "Skip the automatic scope-change carry-over (see docs/ROADMAP.md's 'Scope stability' "
            "note): normally, if this run's own scope has no active archive entries yet, evolve "
            "auto-carries-over the most recent other-scope run's surviving representatives before "
            "generation 1. Pass this for a deliberate cold start (e.g. the confirmatory holdout "
            "campaign, which needs a frozen scope with no inherited history by design). Implied "
            "by --fresh-start."
        ),
    ),
    workers: int | None = typer.Option(
        # Was `os.cpu_count() or 4`, which meant this option was NEVER None and therefore always
        # overrode the auto-detection path -- inside a container os.cpu_count() reports the host's
        # cores, so the baseline pass was sized for a machine the job does not have. Defaulting to
        # None hands the decision to evolution/concurrency.py::resolve_concurrency instead.
        None,
        "--workers",
        help="Per-star process pool size for the one-time BLS baseline benchmark pass ONLY -- "
        "candidate funnel evaluation itself is concurrency-controlled separately by "
        "--budgets-config's max_concurrent_candidates/max_concurrent_evaluations_per_candidate. "
        "Default: auto-detect from container CPU limits (cgroup quota / CPU affinity / "
        "MERIDIA_CPU_BUDGET, see src/meridia/utils/cpu.py); pass explicitly to override. "
        "Found (2026-09-08) that this command never exposed a --workers flag at all, unlike "
        "benchmark/carry-over -- ensure_baseline_rows silently defaulted to max_workers=1, so "
        "every `evolve` run's baseline pass ran fully serial across the whole manifest regardless "
        "of available cores, even though the funnel's own concurrency is carefully tuned "
        "elsewhere (see configs/budgets.railway.yaml's 1-worker-per-vCPU heuristic).",
    ),
) -> None:
    """Run the autonomous LLM research loop: propose detector variants, sandbox-execute them,
    benchmark through the staged funnel, and select each generation's champion. Never touches
    the holdout split. Makes real, billed calls to the Anthropic API."""
    if resume and fresh_start:
        raise typer.BadParameter("--resume and --fresh-start are mutually exclusive")
    output_dir.mkdir(parents=True, exist_ok=True)

    budgets = load_budgets(budgets_config)
    funnel_config = load_funnel_config(funnel_config_path)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    prompting_config = (
        load_prompting_config(prompting_config_path)
        if prompting_config_path.exists()
        else PromptingConfig()
    )
    property_check_config = (
        load_property_check_config(property_check_config_path)
        if property_check_config_path.exists()
        else PropertyCheckConfig()
    )
    pricing = yaml.safe_load(pricing_config.read_text())["models"]

    try:
        llm_provider = AnthropicProvider(
            model=model, max_output_tokens=budgets.llm_max_output_tokens
        )
    except MissingAPIKeyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None

    manifest = DatasetManifest.load(dataset_manifest)
    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()

    scope_key = scope_key_for(manifest, funnel_config, seed)
    typer.echo(f"Scope: {scope_key}")

    if resume:
        typer.echo(
            f"Resuming evolve: up to {generations} more generation(s) "
            f"population={population} model={model} dataset='{manifest.dataset_name}'"
        )
    else:
        typer.echo(
            f"Starting evolve: generations={generations} population={population} "
            f"model={model} dataset='{manifest.dataset_name}'"
        )

    previous_sigint_handler = signal.signal(signal.SIGINT, _sigint_handler)
    try:
        summary = run_evolution(
            generations,
            population,
            manifest,
            cache_dir,
            seed,
            llm_provider,
            store,
            budgets,
            funnel_config,
            pricing,
            selection_config=selection_config,
            prompting_config=prompting_config,
            property_check_config=property_check_config,
            on_progress=lambda msg: typer.echo(msg),
            fresh_start=fresh_start,
            resume=resume,
            no_carry_over=no_carry_over or fresh_start,
            # `0` is treated as unset, not as a literal zero-worker request -- see
            # concurrency.py::_override_or.
            baseline_workers_override=workers,
        )
    except (ResumeTargetNotFoundError, RunAlreadyInProgressError, ResumeConfigMismatchError) as exc:
        store.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None
    except KeyboardInterrupt:
        store.close()
        typer.echo("\nevolve stopped (Ctrl-C)", err=True)
        raise typer.Exit(code=130) from None
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)
    store.close()

    typer.echo("\nChampion history:")
    for record in summary.champion_history:
        score_str = (
            f"{record.champion_recall_score:.3f}"
            if record.champion_recall_score is not None
            else "n/a"
        )
        typer.echo(
            f"  gen {record.generation}: champion={record.champion_candidate_id or 'baseline'} "
            f"recall_score={score_str} promoted={record.promoted} candidates_tried={record.candidates_tried}"
        )
    typer.echo(
        f"\nTotal cost: ${summary.total_cost_usd:.4f} | LLM calls: {summary.total_llm_calls} | "
        f"stop_reason={summary.stop_reason or 'completed all generations'}"
    )
    # Roadmap 6.0.4: printed ONCE at the end of the run, deliberately not per-generation -- every
    # recall_score/F(q) above is a mixed-N aggregate.
    from meridia.evaluation.completeness_regimes import BENCHMARK_REGIME_CAVEAT

    typer.echo("")
    typer.echo(BENCHMARK_REGIME_CAVEAT)

    summary_payload = {
        "generations_run": summary.generations_run,
        "champion_history": [
            {
                "generation": r.generation,
                "champion_candidate_id": r.champion_candidate_id,
                "champion_recall_score": r.champion_recall_score,
                "promoted": r.promoted,
                "candidates_tried": r.candidates_tried,
            }
            for r in summary.champion_history
        ],
        "total_cost_usd": summary.total_cost_usd,
        "total_llm_calls": summary.total_llm_calls,
        "stop_reason": summary.stop_reason,
        "final_champion_recall_score": summary.final_champion_recall_score,
    }
    summary_path = output_dir / "evolve_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2))
    typer.echo(f"Wrote summary: {summary_path}")


@app.command(name="benchmark-reference")
def benchmark_reference(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"), "--funnel-config", help="Staged funnel config YAML"
    ),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    seed: int = typer.Option(42, help="Injection-parameter sampling seed (must match evolve's)"),
    workers: int = typer.Option(
        # Left as-is by the dynamic CPU-scaling change: separate operator-invoked command, not
        # part of an `evolve` run's fan-out.
        os.cpu_count() or 4,
        "--workers",
        help="Per-star process pool size for the BLS baseline + reference benchmark passes "
        "(each star is independent; pass 1 for the original serial behavior)",
    ),
    detector: str = typer.Option(
        "tls",
        "--detector",
        help="Which trusted reference detector to benchmark: 'tls' (real transitleastsquares -- "
        "docs/ENDPOINT.md's primary comparator, ~1-1.5h for the full validation split at "
        "--workers 1, the default) or 'tls-like' (the fast hand-written approximation, retained "
        "as a cheap local control, ~0.7s/star).",
    ),
) -> None:
    """Benchmark a trusted reference detector under the exact stage3 protocol the BLS baseline
    gets and insert it into the behavioral archive as a quarantined entry (status='reference':
    displayed on the dashboard, never sampled as a parent, never shown to the LLM -- see
    docs/ENDPOINT.md). No LLM calls; runs the detector in-process over the validation split."""
    import inspect

    from meridia.evolution.loop import run_reference_benchmark

    if detector == "tls":
        from meridia.detectors.reference import tls_reference

        chosen_detector = tls_reference.TLSReferenceDetector()
        source_code = inspect.getsource(tls_reference)
        hypothesis = (
            f"Real Transit Least Squares (transitleastsquares {chosen_detector.package_version}, "
            "Hippke & Heller 2019) reference detector -- docs/ENDPOINT.md's primary comparator."
        )
    elif detector == "tls-like":
        from meridia.detectors.reference import tls_like

        chosen_detector = tls_like.TLSLikeDetector()
        source_code = inspect.getsource(tls_like)
        hypothesis = (
            "Hand-written TLS-like reference control: BLS-seeded period search + "
            "smoothed-trapezoid refit of the top peaks, scored by delta-chi2 vs a flat model. "
            "Retained as a fast local sanity control -- docs/ENDPOINT.md's primary comparator "
            "is real TLS (--detector tls)."
        )
    else:
        typer.echo(f"Unknown --detector {detector!r}: expected 'tls' or 'tls-like'.", err=True)
        raise typer.Exit(code=1)

    funnel_config = load_funnel_config(funnel_config_path)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    manifest = DatasetManifest.load(dataset_manifest)
    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()

    report = run_reference_benchmark(
        chosen_detector,
        source_code,
        hypothesis,
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        selection_config,
        log=lambda msg: typer.echo(msg),
        max_workers=workers,
    )
    store.close()

    if report.already_present:
        typer.echo(
            "Reference entry with identical source already in the archive -- nothing inserted."
        )
    else:
        typer.echo(f"Archive insertion outcome: {report.archive_outcome}")

    f_ref = f"{report.fitness_reference:.3f}" if report.fitness_reference is not None else "n/a"
    f_bls = f"{report.fitness_baseline:.3f}" if report.fitness_baseline is not None else "n/a"
    typer.echo(f"\nF(q={report.q}) -- {report.detector_name}: {f_ref} | BLS baseline: {f_bls}")
    if report.bootstrap is not None:
        b = report.bootstrap
        typer.echo(
            f"Paired star bootstrap dF (reference - baseline): {b.delta_observed:+.3f} "
            f"[{b.ci_lower:+.3f}, {b.ci_upper:+.3f}] 95% CI, p={b.p_value:.4f}, "
            f"n_stars={b.n_stars}, B={b.n_resamples}"
        )
    if detector == "tls":
        typer.echo(
            "\nInterpretation (docs/ENDPOINT.md, diagnostic on the VALIDATION split, not a "
            "result): the real TLS reference is now the preregistered PRIMARY comparator, so "
            "this is a genuine wiring/calibration check, not the old hand-rolled-approximation "
            "framing -- if the reference loses to BLS here, that is a wiring alarm (grid bounds, "
            "normalization, thresholding) that should be resolved BEFORE trusting the endpoint, "
            "not dismissed as 'indicts the reference, not the metric'."
        )
    else:
        typer.echo(
            "\nInterpretation (docs/ENDPOINT.md, diagnostic on the VALIDATION split, not a "
            "result): this is the fast LOCAL sanity control, not the endpoint's primary "
            "comparator (real TLS, --detector tls) -- it beating BLS is a quick pipeline sanity "
            "check; it losing indicts this hand-rolled approximation, not the metric."
        )


@app.command(name="tls-correlation-check")
def tls_correlation_check_command(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"), "--funnel-config", help="Staged funnel config YAML"
    ),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    seed: int = typer.Option(42, help="Injection-parameter sampling seed (must match evolve's)"),
    workers: int = typer.Option(
        os.cpu_count() or 4,
        "--workers",
        help="Per-star process pool size for the BLS baseline + TLS reference benchmark passes "
        "(each star is independent; pass 1 for the original serial behavior)",
    ),
    force_recompute: bool = typer.Option(
        False,
        "--force-recompute",
        help="Bypass the BLS baseline-cache and TLS reference-cache reads and recompute both "
        "row sets from scratch (does not overwrite an already-persisted cache row).",
    ),
) -> None:
    """Diagnostic-only (Phase A, docs/ROADMAP.md). Measures BLS-rank vs TLS-rank correlation on
    the validation split's injected universe by joining the two already-cache-shaped row sets
    `ensure_baseline_rows`/`ensure_reference_rows` independently produce -- NOT a new
    per-candidate TLS evaluation path. No LLM calls, no archive/prompt side effects (never calls
    Archive.insert, never touches the archive or candidates tables at all)."""
    from meridia.evolution.funnel import _PreparedStarCache
    from meridia.evolution.loop import ensure_tls_correlation_check

    funnel_config = load_funnel_config(funnel_config_path)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    manifest = DatasetManifest.load(dataset_manifest)
    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()

    stats = ensure_tls_correlation_check(
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        _PreparedStarCache(),
        selection_config,
        log=lambda msg: typer.echo(msg),
        max_workers=workers,
        force_recompute=force_recompute,
    )
    store.close()

    typer.echo(
        f"\nn_items={stats.n_items} (weak={stats.n_items_weak}, moderate={stats.n_items_moderate}, "
        f"easy={stats.n_items_easy}, control={stats.n_items_control}, "
        f"real_far={stats.n_items_real_far}) -- n_items covers the FULL joined stage3 row "
        "universe, not just the three named difficulty tiers"
    )
    if stats.n_items_dropped_asymmetric:
        typer.echo(
            f"{stats.n_items_dropped_asymmetric} row(s) present on only one side of the BLS/TLS "
            "row sets were dropped from the join (see log above)"
        )
    if stats.kendall_tau is not None:
        typer.echo(
            f"Kendall's tau (headline): {stats.kendall_tau:.4f} (p={stats.kendall_pvalue:.4f})"
        )
    else:
        typer.echo("Kendall's tau: n/a (fewer than 2 scoreable joined items)")
    if stats.spearman_rho is not None:
        typer.echo(
            f"Spearman's rho (secondary): {stats.spearman_rho:.4f} (p={stats.spearman_pvalue:.4f})"
        )
    else:
        typer.echo("Spearman's rho: n/a (fewer than 2 scoreable joined items)")
    if stats.weak_case_spearman_rho is not None:
        typer.echo(f"Weak-case Spearman's rho: {stats.weak_case_spearman_rho:.4f}")
    else:
        typer.echo("Weak-case Spearman's rho: n/a (fewer than 2 scoreable weak-case items)")
    if stats.recovery_concordance is not None:
        typer.echo(
            f"Recovery concordance (BLS/TLS matched-FPR pass/fail agreement): {stats.recovery_concordance:.1%}"
        )
    else:
        typer.echo("Recovery concordance: n/a (one or both matched-FPR thresholds undefined)")


@app.command(name="quality-gap-check")
def quality_gap_check_command(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
) -> None:
    """Diagnostic-only, NOT a gate. Computes and caches, per star, this pipeline's REAL
    cadence-exclusion behavior (`quality_raw != 0` -- stricter than lightkurve's advertised
    "default" bitmask; see `data/quality_gaps.py`'s module docstring) as seed-independent quality-
    gap INTERVALS, for every `ok` star in `dataset_manifest`. It no longer computes transit-overlap
    fractions -- that moved to `meridia gap-recall-impact`, which computes overlap fresh at join
    time using each scored row's own real per-item seed and real injected rp_rs (see that
    command's docstring for why: one hardcoded seed here could never match the 8 per-item seeds
    real stage3 scoring actually uses). This command's output feeds `run_health.py`'s informational
    DB-wide gap-interval summary line, NOT `gap-recall-impact` (which recomputes independently,
    every invocation). Assumes `prewarm_star_cache.py`/an earlier `evolve` run has already cached
    each star's raw FITS file -- never downloads. Thin wrapper around
    `quality_gaps.run_quality_gap_sweep`, the same function `scripts/quality_gap_check.py` calls."""
    from meridia.data.quality_gaps import format_quality_gap_sweep_summary, run_quality_gap_sweep

    manifest = DatasetManifest.load(dataset_manifest)
    entries = [e for e in manifest.entries if e.status == "ok"]

    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    try:
        checks = run_quality_gap_sweep(entries, cache_dir, store, log=lambda msg: typer.echo(msg))
    finally:
        store.close()

    typer.echo("\n" + format_quality_gap_sweep_summary(checks))
    typer.echo(f"done: {len(checks)}/{len(entries)} stars checked")


def _load_cached_detector_rows(
    store: EvolutionStore,
    detector: str,
    manifest_hash: str,
    seed: int,
    funnel_config_hash: str,
) -> tuple[list[dict], str]:
    """Shared by `gap-recall-impact` and `benchmark-n-mix` (6.0.4): resolve `--detector` to an
    ALREADY-CACHED `val_raw_rows` set plus its canonical detector name. Never triggers a fresh
    compute pass -- exits with the same operator-facing "run X first" message on a cache miss that
    `gap-recall-impact` printed before this was extracted."""
    if detector == "baseline":
        cache_key = f"{manifest_hash}:{seed}:{funnel_config_hash}"
        cached = store.get_cached_baseline(cache_key)
        if cached is None:
            typer.echo(
                "No cached baseline rows found for this (manifest, seed, funnel-config) "
                "scope. Run `meridia benchmark-reference` or `meridia tls-correlation-check` "
                "first (either populates baseline_cache), or an `evolve` run over this same "
                "manifest/seed/funnel-config -- this command never triggers a fresh compute "
                f"pass itself. cache_key={cache_key!r}",
                err=True,
            )
            raise typer.Exit(code=1)
        return cached["val_raw_rows"], "baseline"

    from meridia.evolution.loop import _reference_cache_key

    if detector == "tls":
        from meridia.detectors.reference import tls_reference

        chosen_detector = tls_reference.TLSReferenceDetector()
    elif detector == "tls-like":
        from meridia.detectors.reference import tls_like

        chosen_detector = tls_like.TLSLikeDetector()
    else:
        typer.echo(
            f"Unknown --detector {detector!r}: expected 'baseline', 'tls', or 'tls-like'.",
            err=True,
        )
        raise typer.Exit(code=1)

    cache_key = _reference_cache_key(chosen_detector, manifest_hash, seed, funnel_config_hash)
    rows = store.get_cached_reference_rows(cache_key)
    if rows is None:
        typer.echo(
            f"No cached reference rows found for detector {detector!r} on this "
            "(manifest, seed, funnel-config) scope. Run `meridia benchmark-reference "
            f"--detector {detector}` or `meridia tls-correlation-check` first (either "
            "populates reference_cache) -- this command never triggers a fresh compute "
            f"pass itself. cache_key={cache_key!r}",
            err=True,
        )
        raise typer.Exit(code=1)
    return rows, chosen_detector.name


@app.command(name="benchmark-n-mix")
def benchmark_n_mix_command(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    seed: int = typer.Option(
        42,
        "--base-seed",
        "--seed",
        help="Which cached baseline/reference SCOPE to read (matches `ensure_baseline_rows`'s own "
        "cache-key seed) -- NOT a filter on individual items.",
    ),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"),
        "--funnel-config",
        help="Staged funnel config YAML -- needed to derive the same cache key "
        "ensure_baseline_rows/ensure_reference_rows use, NOT to run a fresh funnel pass.",
    ),
    detector: str = typer.Option(
        "baseline",
        "--detector",
        help="Which already-cached row set to read: 'baseline' (BLS) or 'tls'/'tls-like'.",
    ),
    q: float = typer.Option(
        0.10, "--q", help="Matched-FPR quantile, same convention as fitness.py/selection.yaml"
    ),
    json_out: Path | None = typer.Option(
        None,
        "--json-out",
        help="Optional path to also dump the report as JSON (dataclasses.asdict(report), plain "
        "str/int/float/None/list-of-dataclass fields only -- no encoder needed). Additive: the "
        "human-readable text report above is always printed regardless of this flag. Exists so a "
        "durable artifact (e.g. a Railway job uploading this to a results tag) can carry real "
        "structured numbers rather than only the text blob.",
    ),
) -> None:
    """Roadmap 6.0.4/6.0.8: report this benchmark's own POPULATION MIX by observed-transit count --
    what fraction of injected case-rows sit in the few-transit regime (N_eff<=2, where the
    achievable completeness ceiling is ~50-60%) vs many-transit (N_eff>=3) -- plus each bucket's
    recovery rate at the matched-FPR threshold.

    This is the "calibrate" half of 6.0.4: everywhere else the fix is a caveat saying a figure is a
    mixed-N aggregate; this command says by how much. It does NOT restratify F(q) itself (an
    explicit non-goal -- a candidate's F(q) is averaged over many stars/cases/seeds spanning a
    range of N and has no single principled N to bucket by).

    The few-transit share is reported as ONE CONTINUOUS NUMBER (roadmap 6.0.8), not a bracket: each
    row's `N_eff` -- a coverage-weighted effective transit count from
    `data/quality_gaps.py::compute_transit_coverage` (`N_eff = sum(c_i)`, `c_i` a per-epoch
    coverage fraction against quality-mask gap intervals, `sqrt(N_eff)` the relative SNR versus a
    fully-sampled star) -- replaces the original 6.0.4 report's two hardcoded counting extremes
    ("nominal": every enumerated epoch, including gap-overlapping ones; "gap-corrected": those
    epochs subtracted entirely), which on the real PR #122 production run bracketed the few-transit
    share 5.7%-62.3% -- too wide to be a useful single number. See
    `evolution/gap_recall_impact.py::compute_benchmark_n_mix`'s docstring for the model and
    `data/quality_gaps.py`'s module docstring for why the fix is continuous coverage, not a
    narrower bracket.

    INVALIDATED, not merely provisional: the PR #122 production run (seed=42) that produced the
    5.7%-62.3% figure above was computed under `injection/sampling.py`'s pre-fix `[2,10]` day
    period distribution, which structurally excluded N=1 and under-represented N=2 relative to
    the documented/intended `[0.5,15]` day range that sampler now actually draws from (v3, see
    that module's version-history comment). That figure is not a looser bound on the real
    picture -- it was computed against a distribution that no longer exists. A re-run against the
    corrected `[0.5,15]` day stratified sampler is the next (human-triggered) validation step;
    until then, no calibrated absolute few-transit share should be inferred from the PR #122
    number.

    OFFLINE ANALYSIS. Reads only already-cached `baseline_cache`/`reference_cache` rows; never
    triggers a fresh funnel/benchmark pass, never downloads anything new. It does pay one FITS
    read + `clean_light_curve` per UNIQUE star in scope to recompute each row's transit geometry
    from that row's own real seed/injected_rp_rs -- the same per-star cost `gap-recall-impact`
    pays, and for the same reason (a persisted `quality_gap_checks` join cannot supply this: since
    PR #114 that table stores no transit counts at all, and its older rows were single-seed)."""
    from meridia.evolution.gap_recall_impact import (
        build_coverage_lookup_for_rows,
        compute_benchmark_n_mix,
        format_benchmark_n_mix_report,
    )
    from meridia.evolution.loop import _hash_funnel_config, _hash_manifest

    funnel_config = load_funnel_config(funnel_config_path)
    manifest = DatasetManifest.load(dataset_manifest)
    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)

    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    try:
        rows, detector_name = _load_cached_detector_rows(
            store, detector, manifest_hash, seed, funnel_config_hash
        )

        gap_lookup = build_coverage_lookup_for_rows(
            rows, cache_dir, log=lambda msg: typer.echo(msg, err=True)
        )

        report = compute_benchmark_n_mix(rows, gap_lookup, q, detector_name, seed)
        typer.echo("")
        typer.echo(format_benchmark_n_mix_report(report))
        if json_out is not None:
            import dataclasses

            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(dataclasses.asdict(report), indent=2, default=str))
            typer.echo(f"\nJSON report written to {json_out}")
    finally:
        store.close()


@app.command(name="gap-recall-impact")
def gap_recall_impact_command(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    seed: int = typer.Option(
        42,
        "--base-seed",
        "--seed",
        help="Which cached baseline/reference SCOPE to read (matches `ensure_baseline_rows`'s own "
        "cache-key seed) -- NOT a filter on individual items. Every row's own real per-item seed "
        "is read from the row itself (`row['seed']`) and used automatically to compute that row's "
        "transit-gap overlap -- see this command's docstring. '--seed' is kept as a deprecated "
        "alias for '--base-seed'.",
    ),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"),
        "--funnel-config",
        help="Staged funnel config YAML -- needed to derive the same cache key "
        "ensure_baseline_rows/ensure_reference_rows use, NOT to run a fresh funnel pass.",
    ),
    detector: str = typer.Option(
        "baseline",
        "--detector",
        help="Which already-cached row set to read: 'baseline' (BLS, via baseline_cache) or a "
        "trusted reference detector name -- 'tls' or 'tls-like' -- read from reference_cache "
        "(mirrors `benchmark-reference`'s --detector option).",
    ),
    min_fraction_to_exclude: float = typer.Option(
        None,
        "--min-fraction-to-exclude",
        help="fraction_transits_affected threshold at/above which an item is excluded "
        "(default: data/quality_gaps.py's DEFAULT_AGGREGATE_FLAG_FRACTION, 0.5)",
    ),
    q: float = typer.Option(
        0.10, "--q", help="Matched-FPR quantile, same convention as fitness.py/selection.yaml"
    ),
) -> None:
    """OFFLINE ANALYSIS, NOT a live scoring change (follow-up to PR #110's quality-gap
    diagnostic). Measures how much BLS/TLS-reference recall would shift if injected-transit items
    whose ground-truth transit window overlaps a quality-mask data gap were excluded or
    down-weighted from scoring -- a go/no-go input for a later, separate decision about whether to
    build a real scoring-path fix. Never triggers a fresh funnel/benchmark pass: reads
    `baseline_cache`/`reference_cache` rows already computed by `benchmark-reference`/
    `tls-correlation-check`/an `evolve` run sharing the same (manifest, --base-seed, funnel-config)
    scope, and fails with a clear message (telling the operator what to run first) on a cache miss.

    Transit-gap overlap is computed FRESH, at join time, for every row -- using that row's own
    real per-item `seed` and real `injected_rp_rs` (see `evolution/gap_recall_impact.py`'s module
    docstring for why: real stage3 scoring uses 8 different per-item seeds per star/case, so a
    table keyed by one hardcoded seed could only ever match ~12.5% of rows). Cost: one FITS-read +
    one `clean_light_curve` pass per UNIQUE star in scope (not per row -- a star with 24 rows
    across seeds/cases still costs one load), realistically ~2-16 minutes for 46-119 stars at a
    conservative few-seconds-per-star estimate -- NOT the "zero fresh compute, instant" this
    command used to be before this redesign. This per-star work is NOT shared across separate
    invocations of this command for different --detector values -- each invocation independently
    reloads/re-cleans every star from scratch (found by /code-review); running this once per
    detector (e.g. the default "baseline tls" pair in run_gap_recall_impact_job.sh) roughly
    doubles real wall-clock, not the single-pass estimate above.

    SCOPE NOTE: scoped to BLS/TLS-REFERENCE recall (candidate-independent, run uniformly across
    every star), not necessarily representative of any specific evolved candidate's own stage3
    recall shift -- don't over-read this as universal."""
    from meridia.data.quality_gaps import DEFAULT_AGGREGATE_FLAG_FRACTION
    from meridia.evolution.gap_recall_impact import (
        build_coverage_lookup_for_rows,
        compute_gap_recall_impact,
    )
    from meridia.evolution.loop import _hash_funnel_config, _hash_manifest

    threshold = (
        min_fraction_to_exclude
        if min_fraction_to_exclude is not None
        else DEFAULT_AGGREGATE_FLAG_FRACTION
    )

    funnel_config = load_funnel_config(funnel_config_path)
    manifest = DatasetManifest.load(dataset_manifest)
    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)

    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    try:
        rows, detector_name = _load_cached_detector_rows(
            store, detector, manifest_hash, seed, funnel_config_hash
        )

        gap_lookup = build_coverage_lookup_for_rows(
            rows, cache_dir, log=lambda msg: typer.echo(msg, err=True)
        )

        stats = compute_gap_recall_impact(
            rows,
            gap_lookup,
            q,
            detector_name,
            seed,
            min_fraction_to_exclude=threshold,
        )

        typer.echo(
            f"\ndetector={stats.detector_name} seed={stats.seed} "
            f"min_fraction_to_exclude={stats.min_fraction_to_exclude:.2f} q={q}\n"
        )
        header = (
            f"{'case':<10} {'n_base':>7} {'n_excl':>7} {'recall_base':>12} "
            f"{'recall_excl':>12} {'delta':>8} {'recall_dw':>10} {'ci_base':>18} "
            f"{'stars_excl':>10} verdict"
        )
        typer.echo(header)
        for tier in stats.per_case:
            recall_base = "n/a" if tier.recall_baseline is None else f"{tier.recall_baseline:.3f}"
            recall_excl = "n/a" if tier.recall_excluded is None else f"{tier.recall_excluded:.3f}"
            delta_s = "n/a" if tier.delta is None else f"{tier.delta:+.3f}"
            recall_dw = (
                "n/a" if tier.recall_downweighted is None else f"{tier.recall_downweighted:.3f}"
            )
            ci_s = (
                "n/a"
                if tier.bootstrap_ci_baseline is None
                else f"[{tier.bootstrap_ci_baseline[0]:.3f},{tier.bootstrap_ci_baseline[1]:.3f}]"
            )
            typer.echo(
                f"{tier.case:<10} {tier.n_baseline:>7} {tier.n_excluded:>7} {recall_base:>12} "
                f"{recall_excl:>12} {delta_s:>8} {recall_dw:>10} {ci_s:>18} "
                f"{tier.n_unique_stars_excluded:>10} {tier.verdict}"
            )
            typer.echo(
                f"    n_no_gap_data={tier.n_no_gap_data} "
                f"n_zero_transits_observed={tier.n_zero_transits_observed} "
                f"n_unique_stars_baseline={tier.n_unique_stars_baseline} "
                f"bootstrap_viable={tier.bootstrap_viable}"
            )
            rate_aff = (
                "n/a"
                if tier.recovery_rate_affected is None
                else f"{tier.recovery_rate_affected:.3f}"
            )
            rate_unaff = (
                "n/a"
                if tier.recovery_rate_unaffected is None
                else f"{tier.recovery_rate_unaffected:.3f}"
            )
            rate_diff_s = "n/a" if tier.rate_difference is None else f"{tier.rate_difference:+.3f}"
            rate_ci_s = (
                "n/a"
                if tier.rate_difference_ci is None
                else f"[{tier.rate_difference_ci[0]:+.3f},{tier.rate_difference_ci[1]:+.3f}]"
            )
            significant_s = "n/a" if tier.significant is None else str(tier.significant)
            typer.echo(
                f"    recovery_rate_affected={rate_aff} recovery_rate_unaffected={rate_unaff} "
                f"rate_difference={rate_diff_s} rate_difference_ci={rate_ci_s} "
                f"n_affected={tier.n_affected} n_unaffected={tier.n_unaffected} "
                f"significant={significant_s}"
            )
            # Roadmap 6.0.8: recall_downweighted's own CI (previously had none), and the NEW
            # fine-grained coverage measure -- a DIFFERENT, more granular quantity from the
            # gap-touching fraction above, never conflated with it.
            recall_dw_ci_s = (
                "n/a"
                if tier.recall_downweighted_ci is None
                else f"[{tier.recall_downweighted_ci[0]:.3f},{tier.recall_downweighted_ci[1]:.3f}]"
            )
            mean_coverage_s = (
                "n/a"
                if tier.mean_coverage_fraction is None
                else f"{tier.mean_coverage_fraction:.3f}"
            )
            typer.echo(
                f"    recall_downweighted_ci={recall_dw_ci_s} "
                f"mean_coverage_fraction={mean_coverage_s} "
                f"n_rows_coverage_measured={tier.n_rows_coverage_measured}"
            )

            store.insert_gap_recall_impact_check(
                detector_name=stats.detector_name,
                seed=stats.seed,
                min_fraction_to_exclude=stats.min_fraction_to_exclude,
                manifest_hash=manifest_hash,
                funnel_config_hash=funnel_config_hash,
                case=tier.case,
                n_baseline=tier.n_baseline,
                n_excluded=tier.n_excluded,
                n_no_gap_data=tier.n_no_gap_data,
                n_zero_transits_observed=tier.n_zero_transits_observed,
                recall_baseline=tier.recall_baseline,
                recall_excluded=tier.recall_excluded,
                recall_downweighted=tier.recall_downweighted,
                delta=tier.delta,
                n_unique_stars_baseline=tier.n_unique_stars_baseline,
                n_unique_stars_excluded=tier.n_unique_stars_excluded,
                bootstrap_viable=tier.bootstrap_viable,
                bootstrap_ci_low=(
                    None if tier.bootstrap_ci_baseline is None else tier.bootstrap_ci_baseline[0]
                ),
                bootstrap_ci_high=(
                    None if tier.bootstrap_ci_baseline is None else tier.bootstrap_ci_baseline[1]
                ),
                verdict=tier.verdict,
                n_affected=tier.n_affected,
                n_unaffected=tier.n_unaffected,
                n_recovered_affected=tier.n_recovered_affected,
                n_recovered_unaffected=tier.n_recovered_unaffected,
                recovery_rate_affected=tier.recovery_rate_affected,
                recovery_rate_unaffected=tier.recovery_rate_unaffected,
                rate_difference=tier.rate_difference,
                rate_difference_ci_low=(
                    None if tier.rate_difference_ci is None else tier.rate_difference_ci[0]
                ),
                rate_difference_ci_high=(
                    None if tier.rate_difference_ci is None else tier.rate_difference_ci[1]
                ),
                significant=tier.significant,
                recall_downweighted_ci_low=(
                    None if tier.recall_downweighted_ci is None else tier.recall_downweighted_ci[0]
                ),
                recall_downweighted_ci_high=(
                    None if tier.recall_downweighted_ci is None else tier.recall_downweighted_ci[1]
                ),
                mean_coverage_fraction=tier.mean_coverage_fraction,
                n_rows_coverage_measured=tier.n_rows_coverage_measured,
            )

        # Roadmap 6.0.4: every recall figure this command prints is a mixed-N aggregate. Say so in
        # the OUTPUT, not only in --help.
        from meridia.evaluation.completeness_regimes import BENCHMARK_REGIME_CAVEAT

        typer.echo("")
        typer.echo(BENCHMARK_REGIME_CAVEAT)
    finally:
        store.close()


@app.command(name="evaluate-holdout")
def evaluate_holdout(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"),
        help="Manifest produced by prepare-data. Must be the SAME manifest the campaign being "
        "evaluated was searched on -- entrant selection resolves the archive scope from "
        "(manifest, funnel-config, seed), so a different manifest silently finds no candidate.",
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"),
        "--funnel-config",
        help="The SEARCH-time funnel config the campaign used (for archive-scope resolution "
        "only) -- NOT the battery this command actually evaluates with, which is always "
        "docs/ENDPOINT.md's preregistered K=8 injection seeds / 16 controls regardless of "
        "this file's stage3_injection_seeds/stage3_control_seeds values.",
    ),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    budgets_config: Path = typer.Option(Path("configs/budgets.yaml"), help="Budget limits YAML"),
    seed: int = typer.Option(42, help="Injection-parameter sampling seed (must match evolve's)"),
    workers: int = typer.Option(
        # Left as-is by the dynamic CPU-scaling change: separate operator-invoked command, not
        # part of an `evolve` run's fan-out.
        os.cpu_count() or 4,
        "--workers",
        help="Per-star process pool size for the trusted-detector passes",
    ),
    include_secondary_bls: bool = typer.Option(
        True,
        "--include-secondary-bls/--exclude-secondary-bls",
        help="Also compute the non-primary entrant-vs-BLS contextual number. On by default per "
        "docs/ENDPOINT.md's 'Secondary, disclosed context' section (not a gating claim -- the "
        "primary decision is unaffected). Pass --exclude-secondary-bls to omit it.",
    ),
    allow_holdout: bool = typer.Option(
        False,
        "--allow-holdout",
        help="Required to actually touch the holdout split (safety gate, same convention as "
        "benchmark-baseline). The endpoint 'happens once' per docs/ENDPOINT.md -- do not pass "
        "this without having explicitly decided the campaign being evaluated is ready.",
    ),
) -> None:
    """Run docs/ENDPOINT.md's preregistered confirmatory analysis: select the entrant (highest-
    F(q) active archive representative, excluding reference entries), evaluate it and the real
    TLS reference detector on identical holdout items, and report the primary paired-bootstrap
    decision. Refuses to run without --allow-holdout. No archive/store mutation.

    Cost warning: the TLS reference pass is ~48 detect() calls per holdout star (31 stars), each
    ~20s -- roughly ~1-1.5h even at a handful of --workers. This is a one-time preregistered
    endpoint run, not something to repeat casually; budget accordingly."""
    from meridia.evaluation.holdout import holdout_funnel_config, run_holdout_evaluation

    if not allow_holdout:
        typer.echo(
            "Refusing to touch the holdout split without --allow-holdout. This is the "
            "preregistered endpoint -- see docs/ENDPOINT.md before running it for real.",
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(
        "Note: the TLS reference pass is the primary comparator and is the slow part of this "
        "command (~1-1.5h even parallelized) -- see docs/ENDPOINT.md.",
    )

    funnel_config = load_funnel_config(funnel_config_path)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    budgets = load_budgets(budgets_config)
    manifest = DatasetManifest.load(dataset_manifest)
    scope_key = scope_key_for(manifest, funnel_config, seed)
    typer.echo(f"Scope: {scope_key}")

    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    report = run_holdout_evaluation(
        store,
        scope_key,
        selection_config,
        manifest,
        cache_dir,
        seed,
        holdout_funnel_config(funnel_config),
        budgets.max_candidate_runtime_seconds,
        max_workers=workers,
        include_secondary_bls=include_secondary_bls,
    )
    store.close()

    if report.no_candidate:
        typer.echo(
            "No candidate to evaluate: the best active archive cluster is still the BLS "
            "baseline itself (BLS still seeds the archive at generation 0, even though the "
            "endpoint's comparator is now TLS). Reported as a negative result -- the search "
            "produced nothing to compare."
        )
        return

    typer.echo(
        f"Entrant: candidate {report.entrant.candidate_id} "
        f"({report.n_holdout_stars} holdout stars, q={report.q}) ..."
    )
    f_ent = f"{report.fitness_entrant:.3f}" if report.fitness_entrant is not None else "n/a"
    f_tls = (
        f"{report.fitness_reference_tls:.3f}" if report.fitness_reference_tls is not None else "n/a"
    )
    typer.echo(f"F(q={report.q}) -- entrant: {f_ent} | TLS reference: {f_tls}")
    if report.bootstrap is not None:
        b = report.bootstrap
        typer.echo(
            f"Paired star bootstrap dF (entrant - TLS): {b.delta_observed:+.3f} "
            f"[{b.ci_lower:+.3f}, {b.ci_upper:+.3f}] 95% CI, p={b.p_value:.4f}, "
            f"n_stars={b.n_stars}, B={b.n_resamples}"
        )
    typer.echo(f"\nDecision (docs/ENDPOINT.md): {report.decision}")

    if report.secondary is not None:
        f_bls = (
            f"{report.secondary.fitness_bls:.3f}"
            if report.secondary.fitness_bls is not None
            else "n/a"
        )
        typer.echo(f"\n[Non-primary, contextual] F(q={report.q}) -- BLS baseline: {f_bls}")
        if report.secondary.bootstrap_vs_bls is not None:
            b2 = report.secondary.bootstrap_vs_bls
            typer.echo(
                f"[Non-primary] Paired star bootstrap dF (entrant - BLS): "
                f"{b2.delta_observed:+.3f} [{b2.ci_lower:+.3f}, {b2.ci_upper:+.3f}] 95% CI, "
                f"p={b2.p_value:.4f}"
            )


@app.command(name="reliability-check")
def reliability_check_command(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"),
        help="Manifest produced by prepare-data. Must be the SAME manifest the campaign being "
        "checked was searched on -- champion selection resolves the archive scope from "
        "(manifest, funnel-config, seed), so a different manifest silently finds no candidate.",
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"),
        "--funnel-config",
        help="The SEARCH-time funnel config "
        "the campaign used (for archive-scope resolution and per_star_timeout_seconds only).",
    ),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    budgets_config: Path = typer.Option(Path("configs/budgets.yaml"), help="Budget limits YAML"),
    seed: int = typer.Option(42, help="Must match the campaign's --seed"),
    scope_key_override: str | None = typer.Option(
        None,
        "--scope-key",
        help="Advanced override of the derived scope key (normally computed from "
        "--dataset-manifest/--funnel-config/--seed via scope_key_for). Its manifest_hash "
        "component (the part before the first ':') MUST match _hash_manifest(manifest) for the "
        "manifest actually loaded via --dataset-manifest above, or this hard-errors -- an "
        "unchecked override could silently check one manifest's archive champion while labeling "
        "the report with a DIFFERENT manifest's scope, an inconsistency that would otherwise be "
        "invisible in the output.",
    ),
) -> None:
    """Phase 4.3 (docs/ROADMAP.md): run the held-out DR25-style reliability check on demand
    against a scope's current archive champion -- inverted/scrambled REAL (non-injected)
    VALIDATION-star light curves, reported against a threshold derived from this check's own
    local control distribution (see evaluation/reliability_check.py). Unlike `evaluate-holdout`,
    this is NOT gated behind an --allow-* flag and is explicitly meant to be freely re-runnable:
    it never touches the holdout split, never mutates the archive/selection state, and each call
    just inserts one more `reliability_checks` row (no dedup)."""
    from meridia.evaluation.reliability_check import (
        format_reliability_report,
        persist_reliability_check,
        run_reliability_check,
    )
    from meridia.evolution.loop import _hash_manifest

    funnel_config = load_funnel_config(funnel_config_path)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    budgets = load_budgets(budgets_config)
    manifest = DatasetManifest.load(dataset_manifest)

    if scope_key_override is not None:
        override_manifest_hash = scope_key_override.split(":", 1)[0]
        actual_manifest_hash = _hash_manifest(manifest)
        if override_manifest_hash != actual_manifest_hash:
            typer.echo(
                f"--scope-key {scope_key_override!r}: its manifest_hash component "
                f"({override_manifest_hash}) does not match _hash_manifest(manifest) for the "
                f"manifest loaded from {dataset_manifest} ({actual_manifest_hash}). Refusing to "
                "proceed -- this would silently check one manifest's champion under a scope "
                "labeled for a different manifest. Pass the --dataset-manifest that actually "
                "produced this scope key.",
                err=True,
            )
            raise typer.Exit(code=1)
        scope_key = scope_key_override
    else:
        scope_key = scope_key_for(manifest, funnel_config, seed)
    typer.echo(f"Scope: {scope_key}")

    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    report = run_reliability_check(
        store,
        scope_key,
        selection_config,
        manifest,
        cache_dir,
        seed,
        selection_config.q,
        funnel_config.per_star_timeout_seconds,
        budgets.reliability_check_max_seconds,
        workers=budgets.max_concurrent_evaluations_per_candidate,
    )
    if report is None:
        store.close()
        typer.echo(
            "No candidate to check: this scope's archive has no sampleable entries at all "
            "(nothing has ever been seeded into it)."
        )
        return

    persist_reliability_check(store, None, report)
    store.close()
    typer.echo(format_reliability_report(report))


@app.command(name="real-planet-recall")
def real_planet_recall_command(
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"),
        help="Manifest produced by prepare-data. Must be the SAME manifest the campaign being "
        "checked was searched on -- champion selection resolves the archive scope from "
        "(manifest, funnel-config, seed), so a different manifest silently finds no candidate. "
        "Also used for the real-planet set's manifest-disjointness check.",
    ),
    real_planet_set_path: Path = typer.Option(
        Path("datasets/real_planets.json"),
        "--real-planet-set",
        help="Phase 5.1-A frozen real-confirmed-planet validation set (data/real_planet_set.py).",
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"),
        "--funnel-config",
        help="The SEARCH-time funnel config the campaign used (for archive-scope resolution and "
        "per_star_timeout_seconds only).",
    ),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    seed: int = typer.Option(42, help="Must match the campaign's --seed"),
    allow_sealed: bool = typer.Option(
        False,
        "--allow-sealed",
        help="Required to score against the sealed majority subset of the real-planet set "
        "(mirrors --allow-holdout / RealPlanetSet.sealed_stars's own gate). Without this, only "
        "the small 'open' dev-iteration subset is scored.",
    ),
    scope_key_override: str | None = typer.Option(
        None,
        "--scope-key",
        help="Advanced override of the derived scope key, same validation as "
        "reliability-check's --scope-key: its manifest_hash component must match "
        "_hash_manifest(manifest) for the manifest actually loaded via --dataset-manifest.",
    ),
) -> None:
    """Phase 5.2 (docs/ROADMAP.md): score a scope's current archive champion against the real
    confirmed-planet validation set (Phase 5.1), stratified by observed-event-count, reporting
    each stratum's recall with a Wilson CI and banded against the field's ~50-60% few-transit
    completeness ceiling (5.2-A/B) -- plus each star's real-vs-synthetic-twin divergence (5.1-D),
    surfaced in this same report rather than as separate work. Real (open-set) light curves are
    downloaded via `download_light_curve`/`clean_light_curve`, the same path `prepare-data` uses.
    Sealed stars require --allow-sealed."""
    from meridia.data.real_planet_set import load_real_planet_set
    from meridia.evaluation.real_planet_recall import (
        format_real_planet_recall_report,
        run_real_planet_recall,
    )
    from meridia.evolution.loop import _hash_manifest
    from meridia.preprocessing.clean import clean_light_curve

    funnel_config = load_funnel_config(funnel_config_path)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    manifest = DatasetManifest.load(dataset_manifest)
    real_planet_set = load_real_planet_set(real_planet_set_path, manifest)

    if scope_key_override is not None:
        override_manifest_hash = scope_key_override.split(":", 1)[0]
        actual_manifest_hash = _hash_manifest(manifest)
        if override_manifest_hash != actual_manifest_hash:
            typer.echo(
                f"--scope-key {scope_key_override!r}: its manifest_hash component "
                f"({override_manifest_hash}) does not match _hash_manifest(manifest) for the "
                f"manifest loaded from {dataset_manifest} ({actual_manifest_hash}). Refusing to "
                "proceed -- see reliability-check's identical guard.",
                err=True,
            )
            raise typer.Exit(code=1)
        scope_key = scope_key_override
    else:
        scope_key = scope_key_for(manifest, funnel_config, seed)
    typer.echo(f"Scope: {scope_key}")

    def _light_curve_provider(star):
        lc = download_light_curve(star.tic_id, cache_dir)
        time_arr, flux_arr, flux_err, _report = clean_light_curve(lc)
        return time_arr, flux_arr, flux_err

    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    report = run_real_planet_recall(
        store,
        scope_key,
        selection_config,
        seed,
        real_planet_set,
        _light_curve_provider,
        funnel_config.per_star_timeout_seconds,
        allow_sealed=allow_sealed,
        tmp_dir_root=Path(cache_dir) / "sandbox_tmp",
    )
    store.close()

    if report is None:
        typer.echo(
            "No candidate to check: this scope's archive has no sampleable entries at all "
            "(nothing has ever been seeded into it)."
        )
        return

    typer.echo(format_real_planet_recall_report(report))


@app.command(name="replay-candidate")
def replay_candidate(
    candidate_id: int = typer.Argument(
        ..., help="Candidate id (from evolve.db `candidates` table) to re-run"
    ),
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"),
        help="Manifest to stress-test against -- pass a LARGER dataset than the candidate was "
        "originally scored on for a real power increase, not just a re-run on the same stars",
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"), "--funnel-config", help="Staged funnel config YAML"
    ),
    budgets_config: Path = typer.Option(Path("configs/budgets.yaml"), help="Budget limits YAML"),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    seed: int = typer.Option(42, help="Injection-parameter sampling seed (must match evolve's)"),
    workers: int = typer.Option(
        # Left as-is by the dynamic CPU-scaling change: separate operator-invoked command, not
        # part of an `evolve` run's fan-out.
        os.cpu_count() or 4,
        "--workers",
        help="Per-star process pool size for the baseline pass ONLY -- the funnel replay itself "
        "is concurrency-controlled by --budgets-config's max_concurrent_evaluations_per_candidate. "
        "The os.cpu_count() default is only right on a real machine: inside a container it reports "
        "the HOST's core count, not the plan's vCPU limit, so pass it explicitly there -- "
        "scripts/run_replay_job.sh does, via REPLAY_WORKERS, exactly as run_evolve_job.sh does "
        "for evolve via EVOLVE_WORKERS",
    ),
    result_json: Path | None = typer.Option(
        None,
        "--result-json",
        help="Also write a machine-readable result (stage reached, F(q), bootstrap comparison, "
        "eval counts, timings) to this path -- lets a remote (e.g. Railway) invocation report "
        "results in the same shape as a local run.",
    ),
) -> None:
    """Re-run one previously-generated candidate's exact stored source code through the full
    stage1-3 sandboxed funnel, against whatever --dataset-manifest you point it at, and report a
    paired bootstrap comparison vs the BLS baseline -- a stress test for "was this candidate's
    margin real" independent of the sample size its original generation happened to run under.

    Purely diagnostic: reads the candidate's source from evolve.db but writes nothing back to it
    (no candidates/archive/promotion_attempts rows) -- it cannot affect parent sampling, future
    generations, or promotion decisions no matter what it finds."""
    from meridia.dashboard.queries import load_candidate_detail
    from meridia.evolution.fitness import item_universe_from_rows, score_rows
    from meridia.evolution.funnel import _PreparedStarCache, run_funnel
    from meridia.evolution.loop import ensure_baseline_rows
    from meridia.evolution.statistics import paired_bootstrap_delta
    from meridia.sandbox.pool import CandidateWorkerPool

    db_path = cache_dir / "experiments" / "evolve.db"
    if not db_path.exists():
        typer.echo(f"No evolve.db found at {db_path}", err=True)
        raise typer.Exit(code=1)

    detail = load_candidate_detail(db_path, candidate_id)
    if detail is None:
        typer.echo(f"No candidate {candidate_id} found in {db_path}", err=True)
        raise typer.Exit(code=1)
    source_code = detail["source_code"]
    if not source_code:
        typer.echo(
            f"Candidate {candidate_id} has no stored source (status={detail['status']!r}) -- "
            "nothing to replay",
            err=True,
        )
        raise typer.Exit(code=1)

    _safe_echo(
        f"Replaying candidate {candidate_id} (generation {detail['generation']}, "
        f"original status={detail['status']!r}) against dataset '{dataset_manifest.stem}' ..."
    )

    funnel_config = load_funnel_config(funnel_config_path)
    budgets = load_budgets(budgets_config)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    manifest = DatasetManifest.load(dataset_manifest)

    store = EvolutionStore(db_path)
    store.init_schema()
    star_cache = _PreparedStarCache()
    baseline_dev_score, baseline_val_rows = ensure_baseline_rows(
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        log=_safe_echo,
        max_workers=workers,
    )
    store.close()

    from meridia.cli.watch import expected_stage_evaluations
    from meridia.data.splits import SplitName

    n_dev_stars = len(manifest.stars_in_split(SplitName.DEV))
    n_validation_stars = len(manifest.stars_in_split(SplitName.VALIDATION))
    stage_totals = {
        stage: expected_stage_evaluations(funnel_config, n_dev_stars, n_validation_stars, stage)
        for stage in ("stage1", "stage2", "stage3")
    }
    stage_counts: dict[str, int] = {}

    def _on_evaluation(event) -> None:
        stage_counts[event.stage] = stage_counts.get(event.stage, 0) + 1
        total = stage_totals.get(event.stage)
        _safe_echo(
            f"[{event.stage} {stage_counts[event.stage]}/{total}] "
            f"{event.tic_id} case={event.case} seed={event.seed} "
            f"status={event.status} elapsed={event.elapsed_seconds:.1f}s"
        )

    # One persistent worker pool for this candidate's whole funnel run, same pattern as
    # evolution/loop.py (the other legitimate CandidateWorkerPool call site) -- amortizes
    # Python/numpy/astropy import cost across every (star, case, seed) evaluation instead of
    # spawning a fresh subprocess per item (run_funnel's _InlineSandboxPool fallback when no pool
    # is passed). NOTE: once a pool is passed, run_funnel's concurrency comes solely from the
    # pool's worker count (budgets.max_concurrent_evaluations_per_candidate) -- --workers above
    # controls only the baseline pass's parallelism, not this funnel run.
    def _write_result_json(payload: dict) -> None:
        if result_json is not None:
            result_json.write_text(json.dumps(payload, indent=2))

    sandbox_tmp_root = Path(cache_dir) / "sandbox_tmp"
    funnel_start = time.monotonic()
    with CandidateWorkerPool(
        source_code,
        budgets.max_concurrent_evaluations_per_candidate,
        tmp_dir_root=sandbox_tmp_root,
    ) as pool:
        funnel_result = run_funnel(
            source_code,
            manifest,
            cache_dir,
            seed,
            funnel_config,
            budgets.max_candidate_runtime_seconds,
            baseline_dev_score,
            star_cache=star_cache,
            max_concurrent_evaluations=budgets.max_concurrent_evaluations_per_candidate,
            on_evaluation=_on_evaluation,
            pool=pool,
        )
    funnel_wall_seconds = time.monotonic() - funnel_start

    result: dict = {
        "candidate_id": candidate_id,
        "dataset_manifest": str(dataset_manifest),
        "stage_reached": funnel_result.stage_reached,
        "passed": funnel_result.passed,
        "error": funnel_result.error,
        "stage_eval_counts": stage_counts,
        "stage_expected_eval_counts": stage_totals,
        "stage_runtimes_seconds": funnel_result.stage_runtimes,
        "funnel_wall_seconds": funnel_wall_seconds,
    }

    _safe_echo(f"\nStage reached: {funnel_result.stage_reached}  passed: {funnel_result.passed}")
    if funnel_result.error:
        _safe_echo(f"error: {funnel_result.error}")
    if funnel_result.stage3_raw_rows is None:
        _safe_echo("No stage3 rows produced -- candidate did not reach/survive stage3 this run.")
        _write_result_json(result)
        raise typer.Exit(code=0)

    universe = item_universe_from_rows([baseline_val_rows])
    scored = score_rows(funnel_result.stage3_raw_rows, selection_config.q, universe)
    baseline_scored = score_rows(baseline_val_rows, selection_config.q, universe)
    bootstrap = paired_bootstrap_delta(
        funnel_result.stage3_raw_rows, baseline_val_rows, selection_config.q, seed
    )

    result["q"] = selection_config.q
    result["fitness_candidate"] = scored.fitness
    result["fitness_baseline"] = baseline_scored.fitness

    f_cand = f"{scored.fitness:.3f}" if scored.fitness is not None else "n/a"
    f_base = f"{baseline_scored.fitness:.3f}" if baseline_scored.fitness is not None else "n/a"
    _safe_echo(
        f"\nF(q={selection_config.q}) -- candidate {candidate_id}: {f_cand} | baseline: {f_base}"
    )
    if bootstrap is not None:
        b = bootstrap
        result["bootstrap"] = {
            "delta_observed": b.delta_observed,
            "ci_lower": b.ci_lower,
            "ci_upper": b.ci_upper,
            "p_value": b.p_value,
            "n_stars": b.n_stars,
            "n_resamples": b.n_resamples,
        }
        _safe_echo(
            f"Paired star bootstrap dF (candidate - baseline): {b.delta_observed:+.3f} "
            f"[{b.ci_lower:+.3f}, {b.ci_upper:+.3f}] 95% CI, p={b.p_value:.4f}, "
            f"n_stars={b.n_stars}, B={b.n_resamples}"
        )
        _safe_echo(
            "\nA CI that excludes zero (and p below your chosen alpha) means this margin held up "
            "under a fresh, independently-resampled run -- not just the original generation's "
            "single measurement. A CI straddling zero means the original margin likely was noise."
        )
    else:
        result["bootstrap"] = None
        _safe_echo("Bootstrap comparison unavailable (no shared (tic_id, seed, case) items).")

    _write_result_json(result)


@app.command(name="replay")
def replay(
    cache_dir: Path = typer.Option(
        Path(".cache/meridia"), help="Local cache directory (must contain evolve.db)"
    ),
    q: float = typer.Option(0.10, help="Target false-positive rate for the matched-FPR threshold"),
) -> None:
    """Re-score every stored stage3 candidate under the threshold-matched fitness F(q) and print
    the counterfactual behavioral-signature archive -- no LLM calls, pure recomputation from
    evolve.db. Running this twice must produce identical output (the determinism check)."""
    from meridia.evolution.replay import format_report, replay_history

    db_path = cache_dir / "experiments" / "evolve.db"
    if not db_path.exists():
        typer.echo(f"No evolve.db found at {db_path}", err=True)
        raise typer.Exit(code=1)

    store = EvolutionStore(db_path)
    store.init_schema()
    reports = replay_history(store, q=q)
    store.close()
    typer.echo(format_report(reports, q))


@app.command(name="carry-over-archive")
def carry_over_archive_cmd(
    from_run_id: str | None = typer.Option(
        None,
        "--from-run-id",
        help="A run whose scope to carry FROM (its manifest_hash/funnel_config_hash/seed are "
        "looked up in evolve.db). Mutually exclusive with --from-scope-key; required unless "
        "--from-scope-key is given.",
    ),
    from_scope_key_opt: str | None = typer.Option(
        None,
        "--from-scope-key",
        help="Escape hatch: the source scope_key directly (manifest_hash:funnel_config_hash:seed) "
        "-- needed when the source run predates the hash migration and has no queryable hashes.",
    ),
    dataset_manifest: Path = typer.Option(
        Path(".cache/meridia/datasets/smoke.json"), help="The NEW manifest to carry INTO"
    ),
    cache_dir: Path = typer.Option(Path(".cache/meridia"), help="Local cache directory"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"), "--funnel-config", help="The NEW funnel config to carry INTO"
    ),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    budgets_config: Path = typer.Option(Path("configs/budgets.yaml"), help="Budget limits YAML"),
    seed: int = typer.Option(42, help="Injection-parameter sampling seed for the NEW scope"),
    workers: int = typer.Option(
        # Left as-is by the dynamic CPU-scaling change: separate operator-invoked command, not
        # part of an `evolve` run's fan-out.
        os.cpu_count() or 4,
        "--workers",
        help="Per-star process pool size for the baseline pass",
    ),
    top_k: int | None = typer.Option(
        None,
        "--top-k",
        help="Cap how many source-scope representatives to re-evaluate (highest fitness first). "
        "Always additionally capped by the target scope's real available capacity -- passing a "
        "larger number than that wastes compute on candidates that would just be evicted.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Report which entries would be selected and the target scope's occupancy, without "
        "evaluating or writing anything. Always run this first.",
    ),
    max_wall_seconds: float = typer.Option(
        3600.0,
        "--max-wall-seconds",
        help="Stop starting new re-evaluations once this much wall-clock time has been spent on "
        "this carry-over operation; remaining entries are reported as skipped, not run.",
    ),
) -> None:
    """Re-seed a NEW scope's archive from an OLD scope's surviving active representatives,
    re-evaluating each one's stored source code through the real funnel against the new manifest/
    funnel-config/seed (there is no shortcut: a behavioral signature is only valid for the universe
    it was scored against). Complements `evolve`'s automatic carry-over (which only fires into a
    scope with zero active entries) -- this command also works against an already-warm scope, and
    supports --dry-run for a compute-free preview first."""
    import uuid
    from datetime import datetime

    from meridia.evolution.archive import Archive
    from meridia.evolution.carry_over import carry_over_archive
    from meridia.evolution.funnel import _PreparedStarCache
    from meridia.evolution.loop import ensure_baseline_rows, scope_key_for

    if bool(from_run_id) == bool(from_scope_key_opt):
        typer.echo(
            "Pass exactly one of --from-run-id or --from-scope-key.",
            err=True,
        )
        raise typer.Exit(code=1)

    db_path = cache_dir / "experiments" / "evolve.db"
    if not db_path.exists():
        typer.echo(f"No evolve.db found at {db_path}", err=True)
        raise typer.Exit(code=1)

    store = EvolutionStore(db_path)
    store.init_schema()

    if from_scope_key_opt is not None:
        from_scope_key = from_scope_key_opt
    else:
        scope = store.get_run_scope(from_run_id)
        if scope is None:
            store.close()
            typer.echo(
                f"Run {from_run_id!r} not found, or predates the hash migration (NULL "
                "manifest_hash/funnel_config_hash) -- use --from-scope-key instead.",
                err=True,
            )
            raise typer.Exit(code=1)
        from_scope_key = f"{scope[0]}:{scope[1]}:{scope[2]}"

    funnel_config = load_funnel_config(funnel_config_path)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    budgets = load_budgets(budgets_config)
    manifest = DatasetManifest.load(dataset_manifest)
    to_scope_key = scope_key_for(manifest, funnel_config, seed)
    manifest_hash, funnel_config_hash, _ = to_scope_key.split(":", 2)
    _safe_echo(f"Carrying from scope {from_scope_key} into {to_scope_key}")

    if store.has_prior_carry_over(manifest_hash, funnel_config_hash, seed):
        _safe_echo(
            "Warning: a prior carry-over already targeted this exact scope -- re-running is safe "
            "(deterministic signatures dedupe as cluster_member) but will re-pay full compute."
        )

    from meridia.evolution.fitness import item_universe_from_rows

    star_cache = _PreparedStarCache()
    baseline_dev_score, baseline_val_rows = ensure_baseline_rows(
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        log=_safe_echo,
        max_workers=workers,
    )
    universe = item_universe_from_rows([baseline_val_rows])

    if dry_run:
        # No `runs` row, no baseline-seed write -- a dry run must not touch the store. This means
        # the reported "available slots" can undercount by up to 1 versus the real run IF the
        # target scope has never been seeded at all yet (the baseline would occupy one more slot
        # once genuinely seeded) -- acceptable for a preview; the real run always seeds it first.
        run_id = "dry-run"
        target_archive = Archive(store, to_scope_key, universe, selection_config, seed)
    else:
        run_id = uuid.uuid4().hex
        store.insert_run(
            run_id,
            datetime.now().isoformat(),
            0,
            0,
            "carry-over",
            "carry-over",
            seed,
            manifest_hash,
            funnel_config_hash,
            None,
        )
        target_archive = Archive(store, to_scope_key, universe, selection_config, seed)
        target_archive.seed_baseline(baseline_val_rows, run_id)

    report = carry_over_archive(
        store,
        from_scope_key,
        target_archive,
        funnel_config,
        manifest,
        cache_dir,
        seed,
        run_id,
        baseline_dev_score,
        star_cache,
        budgets.max_candidate_runtime_seconds,
        budgets.max_concurrent_evaluations_per_candidate,
        top_k=top_k,
        dry_run=dry_run,
        max_wall_seconds=max_wall_seconds,
        log=_safe_echo,
    )
    store.close()

    for line in report.summary_lines():
        _safe_echo(line)


@app.command(name="analyze-run")
def analyze_run(
    cache_dir: Path = typer.Option(
        Path(".cache/meridia"), help="Local cache directory (must contain evolve.db)"
    ),
    run_id: str | None = typer.Option(
        None, help="Which run to analyze (defaults to the most recently started run)"
    ),
    budgets_config_path: Path = typer.Option(
        Path("configs/budgets.yaml"), "--budgets-config", help="Budgets config YAML"
    ),
    json_path: Path | None = typer.Option(
        None, "--json", help="Also write the report as JSON to this path"
    ),
    pilot_criteria: bool = typer.Option(
        False,
        "--pilot-criteria",
        help="Also print docs/ROADMAP.md item 1's pass/fail report: >=3 behavioral clusters "
        "beyond baseline, best active F(q) > baseline F(q), zero determinism violations, cost "
        "within max_external_spend_usd",
    ),
) -> None:
    """Deterministic run-health report: cost/call totals, LLM output-truncation rate, prompt-
    cache hit rate, anomalous-NULL-status count, duplicate-evaluation-event sanity check, archive
    parent-sampling concentration, promotion-attempt history, and eval runtime percentiles.
    Read-only, no LLM calls -- replaces manual SQL archaeology with one deterministic run."""
    from meridia.evolution.run_health import (
        build_run_health_report,
        format_report,
        most_recent_run_id,
    )

    db_path = cache_dir / "experiments" / "evolve.db"
    if not db_path.exists():
        typer.echo(f"No evolve.db found at {db_path}", err=True)
        raise typer.Exit(code=1)

    resolved_run_id = run_id or most_recent_run_id(db_path)
    if resolved_run_id is None:
        typer.echo("No runs found in evolve.db", err=True)
        raise typer.Exit(code=1)

    if not budgets_config_path.exists():
        typer.echo(f"No budgets config found at {budgets_config_path}", err=True)
        raise typer.Exit(code=1)

    budgets = load_budgets(budgets_config_path)
    report = build_run_health_report(
        db_path,
        resolved_run_id,
        llm_max_output_tokens=budgets.llm_max_output_tokens,
        max_external_spend_usd=budgets.max_external_spend_usd,
    )
    typer.echo(format_report(report))

    if json_path is not None:
        from dataclasses import asdict

        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(asdict(report), indent=2, default=str))

    if pilot_criteria:
        from meridia.evolution.pilot_criteria import (
            build_pilot_criteria_report,
            format_pilot_criteria_report,
        )

        criteria_report = build_pilot_criteria_report(
            db_path, resolved_run_id, budgets.max_external_spend_usd
        )
        typer.echo("")
        typer.echo(format_pilot_criteria_report(criteria_report))
        if not criteria_report.overall_pass:
            raise typer.Exit(code=1)


@app.command(name="watch")
def watch(
    cache_dir: Path = typer.Option(
        Path(".cache/meridia"), help="Local cache directory (must contain evolve.db)"
    ),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"), "--funnel-config", help="Staged funnel config YAML"
    ),
    run_id: str | None = typer.Option(
        None, help="Which run to watch (defaults to the most recently started run)"
    ),
    interval: float = typer.Option(1.0, help="Poll interval in seconds"),
    max_concurrent_candidates: int = typer.Option(
        4,
        help="Expected candidate concurrency (must match the watched evolve run's budgets.yaml "
        "to size the fan-out display correctly; a mismatch degrades to an overflow line, not a crash)",
    ),
    budgets_config_path: Path = typer.Option(
        Path("configs/budgets.yaml"),
        "--budgets-config",
        help="Budgets config YAML, used for the truncation-rate and near-budget displays",
    ),
) -> None:
    """Live terminal view of an `evolve` invocation: candidates fanning out, per-stage progress,
    and generations accumulating, redrawn in place. Read-only -- no LLM calls, no writes to
    evolve.db. Ctrl-C to exit."""
    from meridia.cli.watch import run_watch

    db_path = cache_dir / "experiments" / "evolve.db"
    if not db_path.exists():
        typer.echo(f"No evolve.db found at {db_path}", err=True)
        raise typer.Exit(code=1)

    run_watch(
        cache_dir,
        funnel_config_path,
        run_id,
        interval,
        max_concurrent_candidates,
        budgets_config_path,
    )


@app.command(name="serve")
def serve(
    cache_dir: Path = typer.Option(
        Path(".cache/meridia"), help="Local cache directory (must contain evolve.db)"
    ),
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    poll_interval_ms: int = typer.Option(
        200, help="WS tailer poll interval against evolve.db, in milliseconds"
    ),
) -> None:
    """Serve a real-time REST/WebSocket API (+ minimal browser frontend) for one or more `evolve`
    runs, backed directly by the live evolve.db. Requires the `serve` extra
    (`pip install -e ".[serve]"`). Read-only -- no writes to evolve.db."""
    import uvicorn

    from meridia.serve.app import create_app

    db_path = cache_dir / "experiments" / "evolve.db"
    if not db_path.exists():
        typer.echo(f"No evolve.db found at {db_path}", err=True)
        raise typer.Exit(code=1)

    fastapi_app = create_app(
        db_path, cache_dir=cache_dir, poll_interval_seconds=poll_interval_ms / 1000
    )
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command(name="dashboard")
def dashboard(
    cache_dir: Path = typer.Option(
        Path(".cache/meridia"), help="Local cache directory (must contain evolve.db)"
    ),
) -> None:
    """Launch the Streamlit evolution dashboard. Requires the `dashboard` extra
    (`pip install -e ".[dashboard]"`). Convenience wrapper -- `streamlit run
    src/meridia/dashboard/app.py` works identically without this command."""
    import os
    import subprocess
    import sys

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    env = os.environ.copy()
    env["MERIDIA_CACHE_DIR"] = str(cache_dir)
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], env=env, check=False)


def _plot_before_after(time, flux_before, flux_after, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(time, flux_before, ".", markersize=1, color="tab:blue")
    axes[0].set_title("Before injection")
    axes[0].set_ylabel("Normalized flux")

    axes[1].plot(time, flux_after, ".", markersize=1, color="tab:orange")
    axes[1].set_title("After injection")
    axes[1].set_ylabel("Normalized flux")
    axes[1].set_xlabel("Time [BTJD]")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


_RENDER_STYLE_CHOICES = ("sphere", "organic", "organic-data", "all")


def _render_3d_demo(time, flux, params, output_dir: Path, render_style: str) -> None:
    """Best-effort 3D render(s) via Shimryn -- non-fatal per style so `demo` still
    succeeds without a running Shimryn instance configured, and one style failing
    doesn't block the others when render_style='all'."""
    from meridia.render.client import ShimrynClient
    from meridia.render.errors import MissingShimrynURLError, ShimrynRenderError
    from meridia.render.ir_translate import build_organic_scene, build_transit_scene

    if render_style not in _RENDER_STYLE_CHOICES:
        typer.echo(
            f"Unknown --render-style '{render_style}' (choices: {', '.join(_RENDER_STYLE_CHOICES)})",
            err=True,
        )
        raise typer.Exit(code=1)

    # (output filename, scene builder) -- builders take (time, flux, params) and
    # return a SceneV1-shaped dict, matching build_transit_scene's signature.
    style_builders = {
        "sphere": ("transit_render.mp4", lambda: build_transit_scene(time, flux, params)),
        "organic": (
            "transit_render_organic.mp4",
            lambda: build_organic_scene(time, flux, params, data_driven=False),
        ),
        "organic-data": (
            "transit_render_organic_data.mp4",
            lambda: build_organic_scene(time, flux, params, data_driven=True),
        ),
    }
    styles_to_render = style_builders.keys() if render_style == "all" else [render_style]

    for style in styles_to_render:
        filename, build_scene = style_builders[style]
        try:
            scene = build_scene()
            client = ShimrynClient()
            render_path = output_dir / filename
            client.render_scene(scene, out_path=render_path)
            client.close()
            typer.echo(f"Saved 3D render ({style}): {render_path}")
        except MissingShimrynURLError as exc:
            typer.echo(f"Skipping 3D render ({style}): {exc}", err=True)
        except (ShimrynRenderError, httpx.HTTPError) as exc:
            typer.echo(f"3D render ({style}) failed, continuing without it: {exc}", err=True)


def _plot_recall_by_case(recall_df, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    if not recall_df.empty:
        ax.bar(recall_df["case"], recall_df["recall"], color="tab:blue")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall (exact + harmonic)")
    ax.set_xlabel("Difficulty case")
    ax.set_title("BLS baseline recall by difficulty")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_runtime_distribution(outcomes: list[StarBenchmarkOutcome], path: Path) -> None:
    runtimes = [o.star_wall_seconds for o in outcomes if o.error is None]
    fig, ax = plt.subplots(figsize=(8, 5))
    if runtimes:
        ax.hist(runtimes, bins=min(len(runtimes), 15), color="tab:orange")
    ax.set_xlabel("Per-star wall time [s]")
    ax.set_ylabel("Count")
    ax.set_title("Per-star benchmark runtime distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    app()

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import json
import os
import signal
from pathlib import Path

import httpx
import matplotlib.pyplot as plt
import typer
import yaml
from dotenv import load_dotenv

load_dotenv()

from transitforge.data.dataset_config import load_dataset_config
from transitforge.data.dataset_manifest import DatasetManifest
from transitforge.data.download import DownloadError, NoDataFoundError, download_light_curve
from transitforge.data.prepare import prepare_dataset
from transitforge.data.splits import SplitName, SplitRatios
from transitforge.detectors.baseline.bls import BLSDetector
from transitforge.evaluation.baseline_benchmark import (
    StarBenchmarkOutcome,
    compute_throughput,
    recall_by_case,
    run_baseline_benchmark,
)
from transitforge.evaluation.benchmark import DEFAULT_CASES, run_benchmark
from transitforge.evaluation.recovery import classify_recovery
from transitforge.evolution.archive import SelectionConfig, load_selection_config
from transitforge.evolution.budgets import load_budgets
from transitforge.evolution.funnel import load_funnel_config
from transitforge.evolution.loop import (
    ResumeConfigMismatchError,
    ResumeTargetNotFoundError,
    RunAlreadyInProgressError,
    run_evolution,
)
from transitforge.evolution.store import EvolutionStore
from transitforge.injection.inject import InjectionParams, inject_transit
from transitforge.llm.anthropic_provider import AnthropicProvider, MissingAPIKeyError
from transitforge.preprocessing.clean import clean_light_curve
from transitforge.sandbox.runner import kill_all_active_sandboxes
from transitforge.utils.timing import Timer

app = typer.Typer(help="TransitForge: LLM-driven exoplanet transit detector discovery.")


def _resolved_source_info() -> str:
    """One line identifying exactly which on-disk copy of transitforge's source actually loaded
    for this invocation, and what git commit it's at -- printed at CLI startup so a launch from
    the "wrong" working directory (e.g. a git worktree) silently running a DIFFERENT checkout's
    possibly-stale code is visible immediately, not only discoverable later by cross-referencing
    persisted DB totals against what the intended code should have computed.

    This exact failure mode burned real API budget once (2026-08-23): `evolve` was launched from
    a worktree via `python -m transitforge.cli.main` with no explicit `PYTHONPATH` override, so
    Python's `-m` module resolution picked up the venv's editable-installed package -- which
    points at the MAIN checkout's `src`, not the worktree's, regardless of the process's cwd. The
    main checkout's local `master` branch was 2 commits behind at the time and still had the
    unscoped `total_cost_usd()`/`total_llm_calls()` bug this project's own run_id-scoping fix
    (PR #32) was meant to close, so the run's budget enforcement silently summed spend across
    every run sharing the DB instead of just its own, and stopped roughly 7x too early. Always
    set `PYTHONPATH` to the intended checkout's `src` directory explicitly when running any
    `transitforge` CLI command from a worktree -- this diagnostic exists to catch it immediately
    if that's ever forgotten again, instead of silently mis-tracking a live run's budget."""
    import subprocess

    import transitforge

    pkg_root = Path(transitforge.__file__).resolve().parents[2]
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
    return f"[env] transitforge loaded from {pkg_root} @ {commit}"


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
    cache_dir: Path = typer.Option(Path(".cache/transitforge"), help="Local cache directory"),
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
    cache_dir: Path = typer.Option(Path(".cache/transitforge"), help="Local cache directory"),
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
        Path(".cache/transitforge/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/transitforge"), help="Local cache directory"),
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
    include_grazing: bool = typer.Option(
        False,
        "--include-grazing",
        help=(
            "Also benchmark a per-star grazing-transit case (impact parameter b in [0.8, 0.95], "
            "same rp_rs as 'easy') -- an untested failure mode, off by default. Skipped for stars "
            "whose geometry can't produce a valid one; see injection.sampling."
        ),
    ),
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
        f"splits={[s.value for s in split]}"
        + (", including grazing case" if include_grazing else "")
        + " ..."
    )

    with Timer() as timer:
        combined_df, outcomes = run_baseline_benchmark(
            manifest,
            cache_dir,
            detector,
            seed,
            splits=tuple(split),
            cases=DEFAULT_CASES,
            include_grazing=include_grazing,
        )
    stats = timer.stats

    recall_df = recall_by_case(combined_df)
    n_stars_success = sum(1 for o in outcomes if o.error is None)
    # Exact mean cases-per-successful-star, not just len(DEFAULT_CASES) -- with --include-grazing
    # some stars get one extra ("grazing") row and some don't (see sample_grazing_impact_param),
    # so a static case count would misstate throughput.
    n_cases_effective = (
        (len(combined_df) / n_stars_success) if n_stars_success else len(DEFAULT_CASES)
    )
    throughput = compute_throughput(
        outcomes, n_cases=n_cases_effective, wall_seconds=stats.wall_seconds
    )
    if include_grazing:
        n_grazing = int((combined_df["case"] == "grazing").sum())
        typer.echo(
            f"Grazing case: {n_grazing}/{n_stars_success} stars got a valid grazing geometry."
        )

    typer.echo("Recall by difficulty case:")
    typer.echo(recall_df.to_string(index=False))
    typer.echo(
        f"Stars: {throughput['n_stars_success']} ok, {throughput['n_stars_failed']} failed. "
        f"Evaluations: {throughput['evaluations']}. "
        f"Throughput: {throughput['end_to_end_evals_per_hour']:.1f} evals/hr end-to-end, "
        f"{throughput['detector_only_evals_per_hour']:.1f} evals/hr detector-only."
    )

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
        "include_grazing": include_grazing,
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
        Path(".cache/transitforge/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/transitforge"), help="Local cache directory"),
    model: str = typer.Option("claude-sonnet-5", help="Anthropic model name"),
    budgets_config: Path = typer.Option(Path("configs/budgets.yaml"), help="Budget limits YAML"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"), "--funnel-config", help="Staged funnel config YAML"
    ),
    pricing_config: Path = typer.Option(Path("configs/llm_pricing.yaml"), help="LLM pricing YAML"),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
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
            on_progress=lambda msg: typer.echo(msg),
            fresh_start=fresh_start,
            resume=resume,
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
        Path(".cache/transitforge/datasets/smoke.json"), help="Manifest produced by prepare-data"
    ),
    cache_dir: Path = typer.Option(Path(".cache/transitforge"), help="Local cache directory"),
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
        help="Per-star process pool size for the BLS baseline + reference benchmark passes "
        "(each star is independent; pass 1 for the original serial behavior)",
    ),
) -> None:
    """Benchmark the hand-written TLS-like reference detector under the exact stage3 protocol
    the BLS baseline gets and insert it into the behavioral archive as a quarantined
    positive-control entry (status='reference': displayed on the dashboard, never sampled as a
    parent, never shown to the LLM -- see docs/ENDPOINT.md). No LLM calls; runs the detector
    in-process over the validation split, which can take a few hours cold (or minutes with
    --workers > 1 once light curves are disk-cached)."""
    import inspect

    from transitforge.detectors.reference import tls_like
    from transitforge.evolution.loop import run_reference_benchmark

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
        tls_like.TLSLikeDetector(),
        inspect.getsource(tls_like),
        "Hand-written TLS-like reference control: BLS-seeded period search + smoothed-trapezoid "
        "refit of the top peaks, scored by delta-chi2 vs a flat model.",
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
    typer.echo(
        "\nInterpretation (docs/ENDPOINT.md, diagnostic on the VALIDATION split, not a result): "
        "reference beating baseline validates the measurement pipeline; reference losing indicts "
        "the hand-rolled reference, not the metric."
    )


@app.command(name="evaluate-holdout")
def evaluate_holdout(
    dataset_manifest: Path = typer.Option(
        Path(".cache/transitforge/datasets/smoke.json"),
        help="Manifest produced by prepare-data. Must be the SAME manifest the campaign being "
        "evaluated was searched on -- entrant selection resolves the archive scope from "
        "(manifest, funnel-config), so a different manifest silently finds no candidate.",
    ),
    cache_dir: Path = typer.Option(Path(".cache/transitforge"), help="Local cache directory"),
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
        os.cpu_count() or 4,
        "--workers",
        help="Per-star process pool size for the trusted-detector passes",
    ),
    include_secondary_tls_like: bool = typer.Option(
        True,
        "--include-secondary-tls-like/--exclude-secondary-tls-like",
        help="Also compute the non-primary entrant-vs-TLS-like contextual number. On by default "
        "per docs/ENDPOINT.md's Amendments entry disclosing it as default context (not a gating "
        "claim -- the primary decision is unaffected). Pass --exclude-secondary-tls-like to omit "
        "it.",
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
    F(q) active archive representative, excluding reference entries), evaluate it and BLSDetector
    on identical holdout items, and report the primary paired-bootstrap decision. Refuses to run
    without --allow-holdout. No archive/store mutation."""
    from transitforge.evaluation.holdout import holdout_funnel_config, run_holdout_evaluation
    from transitforge.evolution.loop import _hash_funnel_config, _hash_manifest

    if not allow_holdout:
        typer.echo(
            "Refusing to touch the holdout split without --allow-holdout. This is the "
            "preregistered endpoint -- see docs/ENDPOINT.md before running it for real.",
            err=True,
        )
        raise typer.Exit(code=1)

    funnel_config = load_funnel_config(funnel_config_path)
    selection_config = (
        load_selection_config(selection_config_path)
        if selection_config_path.exists()
        else SelectionConfig()
    )
    budgets = load_budgets(budgets_config)
    manifest = DatasetManifest.load(dataset_manifest)
    scope_key = f"{_hash_manifest(manifest)}:{_hash_funnel_config(funnel_config)}"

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
        include_secondary_tls_like=include_secondary_tls_like,
    )
    store.close()

    if report.no_candidate:
        typer.echo(
            "No candidate to evaluate: the best active archive cluster is still the BLS "
            "baseline itself. Reported as a negative result, not BLS-vs-BLS."
        )
        return

    typer.echo(
        f"Entrant: candidate {report.entrant.candidate_id} "
        f"({report.n_holdout_stars} holdout stars, q={report.q}) ..."
    )
    f_ent = f"{report.fitness_entrant:.3f}" if report.fitness_entrant is not None else "n/a"
    f_bls = f"{report.fitness_bls:.3f}" if report.fitness_bls is not None else "n/a"
    typer.echo(f"F(q={report.q}) -- entrant: {f_ent} | BLS baseline: {f_bls}")
    if report.bootstrap is not None:
        b = report.bootstrap
        typer.echo(
            f"Paired star bootstrap dF (entrant - BLS): {b.delta_observed:+.3f} "
            f"[{b.ci_lower:+.3f}, {b.ci_upper:+.3f}] 95% CI, p={b.p_value:.4f}, "
            f"n_stars={b.n_stars}, B={b.n_resamples}"
        )
    typer.echo(f"\nDecision (docs/ENDPOINT.md): {report.decision}")

    if report.secondary is not None:
        f_tls = (
            f"{report.secondary.fitness_tls_like:.3f}"
            if report.secondary.fitness_tls_like is not None
            else "n/a"
        )
        typer.echo(f"\n[Non-primary, contextual] F(q={report.q}) -- TLS-like: {f_tls}")
        if report.secondary.bootstrap_vs_tls_like is not None:
            b2 = report.secondary.bootstrap_vs_tls_like
            typer.echo(
                f"[Non-primary] Paired star bootstrap dF (entrant - TLS-like): "
                f"{b2.delta_observed:+.3f} [{b2.ci_lower:+.3f}, {b2.ci_upper:+.3f}] 95% CI, "
                f"p={b2.p_value:.4f}"
            )


@app.command(name="replay-candidate")
def replay_candidate(
    candidate_id: int = typer.Argument(
        ..., help="Candidate id (from evolve.db `candidates` table) to re-run"
    ),
    dataset_manifest: Path = typer.Option(
        Path(".cache/transitforge/datasets/smoke.json"),
        help="Manifest to stress-test against -- pass a LARGER dataset than the candidate was "
        "originally scored on for a real power increase, not just a re-run on the same stars",
    ),
    cache_dir: Path = typer.Option(Path(".cache/transitforge"), help="Local cache directory"),
    funnel_config_path: Path = typer.Option(
        Path("configs/funnel.yaml"), "--funnel-config", help="Staged funnel config YAML"
    ),
    budgets_config: Path = typer.Option(Path("configs/budgets.yaml"), help="Budget limits YAML"),
    selection_config_path: Path = typer.Option(
        Path("configs/selection.yaml"), "--selection-config", help="Archive-selection dials YAML"
    ),
    seed: int = typer.Option(42, help="Injection-parameter sampling seed (must match evolve's)"),
    workers: int = typer.Option(
        os.cpu_count() or 4, "--workers", help="Per-star process pool size for the baseline pass"
    ),
) -> None:
    """Re-run one previously-generated candidate's exact stored source code through the full
    stage1-3 sandboxed funnel, against whatever --dataset-manifest you point it at, and report a
    paired bootstrap comparison vs the BLS baseline -- a stress test for "was this candidate's
    margin real" independent of the sample size its original generation happened to run under.

    Purely diagnostic: reads the candidate's source from evolve.db but writes nothing back to it
    (no candidates/archive/promotion_attempts rows) -- it cannot affect parent sampling, future
    generations, or promotion decisions no matter what it finds."""
    from transitforge.dashboard.queries import load_candidate_detail
    from transitforge.evolution.fitness import item_universe_from_rows, score_rows
    from transitforge.evolution.funnel import _PreparedStarCache, run_funnel
    from transitforge.evolution.loop import ensure_baseline_rows
    from transitforge.evolution.statistics import paired_bootstrap_delta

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

    typer.echo(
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
        log=lambda m: typer.echo(m),
        max_workers=workers,
    )
    store.close()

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
    )

    typer.echo(f"\nStage reached: {funnel_result.stage_reached}  passed: {funnel_result.passed}")
    if funnel_result.error:
        typer.echo(f"error: {funnel_result.error}")
    if funnel_result.stage3_raw_rows is None:
        typer.echo("No stage3 rows produced -- candidate did not reach/survive stage3 this run.")
        raise typer.Exit(code=0)

    universe = item_universe_from_rows([baseline_val_rows])
    scored = score_rows(funnel_result.stage3_raw_rows, selection_config.q, universe)
    baseline_scored = score_rows(baseline_val_rows, selection_config.q, universe)
    bootstrap = paired_bootstrap_delta(
        funnel_result.stage3_raw_rows, baseline_val_rows, selection_config.q, seed
    )

    f_cand = f"{scored.fitness:.3f}" if scored.fitness is not None else "n/a"
    f_base = f"{baseline_scored.fitness:.3f}" if baseline_scored.fitness is not None else "n/a"
    typer.echo(
        f"\nF(q={selection_config.q}) -- candidate {candidate_id}: {f_cand} | baseline: {f_base}"
    )
    if bootstrap is not None:
        b = bootstrap
        typer.echo(
            f"Paired star bootstrap dF (candidate - baseline): {b.delta_observed:+.3f} "
            f"[{b.ci_lower:+.3f}, {b.ci_upper:+.3f}] 95% CI, p={b.p_value:.4f}, "
            f"n_stars={b.n_stars}, B={b.n_resamples}"
        )
        typer.echo(
            "\nA CI that excludes zero (and p below your chosen alpha) means this margin held up "
            "under a fresh, independently-resampled run -- not just the original generation's "
            "single measurement. A CI straddling zero means the original margin likely was noise."
        )
    else:
        typer.echo("Bootstrap comparison unavailable (no shared (tic_id, seed, case) items).")


@app.command(name="replay")
def replay(
    cache_dir: Path = typer.Option(
        Path(".cache/transitforge"), help="Local cache directory (must contain evolve.db)"
    ),
    q: float = typer.Option(0.10, help="Target false-positive rate for the matched-FPR threshold"),
) -> None:
    """Re-score every stored stage3 candidate under the threshold-matched fitness F(q) and print
    the counterfactual behavioral-signature archive -- no LLM calls, pure recomputation from
    evolve.db. Running this twice must produce identical output (the determinism check)."""
    from transitforge.evolution.replay import format_report, replay_history

    db_path = cache_dir / "experiments" / "evolve.db"
    if not db_path.exists():
        typer.echo(f"No evolve.db found at {db_path}", err=True)
        raise typer.Exit(code=1)

    store = EvolutionStore(db_path)
    store.init_schema()
    reports = replay_history(store, q=q)
    store.close()
    typer.echo(format_report(reports, q))


@app.command(name="analyze-run")
def analyze_run(
    cache_dir: Path = typer.Option(
        Path(".cache/transitforge"), help="Local cache directory (must contain evolve.db)"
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
    from transitforge.evolution.run_health import (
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
        from transitforge.evolution.pilot_criteria import (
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
        Path(".cache/transitforge"), help="Local cache directory (must contain evolve.db)"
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
    from transitforge.cli.watch import run_watch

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
        Path(".cache/transitforge"), help="Local cache directory (must contain evolve.db)"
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

    from transitforge.serve.app import create_app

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
        Path(".cache/transitforge"), help="Local cache directory (must contain evolve.db)"
    ),
) -> None:
    """Launch the Streamlit evolution dashboard. Requires the `dashboard` extra
    (`pip install -e ".[dashboard]"`). Convenience wrapper -- `streamlit run
    src/transitforge/dashboard/app.py` works identically without this command."""
    import os
    import subprocess
    import sys

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    env = os.environ.copy()
    env["TRANSITFORGE_CACHE_DIR"] = str(cache_dir)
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
    from transitforge.render.client import ShimrynClient
    from transitforge.render.errors import MissingShimrynURLError, ShimrynRenderError
    from transitforge.render.ir_translate import build_organic_scene, build_transit_scene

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

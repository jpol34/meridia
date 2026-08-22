from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from transitforge.dashboard import queries
from transitforge.dashboard.data_sources import resolve_db_path, resolve_manifest_path
from transitforge.data.dataset_manifest import DatasetManifest
from transitforge.data.splits import SplitName
from transitforge.evaluation.benchmark import DEFAULT_CASES
from transitforge.evolution.funnel import FunnelConfig, load_funnel_config

# Mirrors dashboard/theme.py's status palette (kept in sync by convention, not import) --
# dashboard/theme.py imports streamlit/altair at module level, both of which are in the
# `dashboard` optional-dependencies group, not this package's main dependencies. Importing it here
# would make `transitforge watch` (a core CLI command) silently require the dashboard extra.
COLOR_CHAMPION = "#2E7D32"  # green -- promoted / current champion
COLOR_NEUTRAL = "#616161"  # gray -- rejected, not promoted / in-flight
COLOR_WARNING = "#C62828"  # red -- crashed / error
COLOR_ACCENT = "#1565C0"  # blue -- headers, secondary emphasis

_N_INJECTED_CASES = sum(1 for c in DEFAULT_CASES if c.rp_rs is not None)
_EVENTS_FEED_ROWS = 10


def expected_stage_evaluations(
    funnel_config: FunnelConfig, n_dev_stars: int, n_validation_stars: int, stage: str
) -> int | None:
    """Exact done/total denominator for one funnel stage, replicating
    `evolution/funnel.py::run_funnel`'s `work_items` construction (`_run_stage`) without actually
    running it. The `max(1, ...)` clamps on stage3's seed counts mirror `run_funnel`'s own
    clamping (`max(1, funnel_config.stage3_injection_seeds)` / `max(1,
    funnel_config.stage3_control_seeds)`) -- without them this would wrongly compute a total of 0
    for a `funnel.yaml` that sets either to 0, instead of matching the real, clamped-up behavior.
    Returns None for an unrecognized stage name (defensive; every real caller passes
    "stage1"/"stage2"/"stage3")."""
    n_pre_stage3_cases = 4 if not funnel_config.skip_control_before_stage3 else 3
    if stage == "stage1":
        return min(funnel_config.stage1_n_dev_stars, n_dev_stars) * n_pre_stage3_cases
    if stage == "stage2":
        return n_dev_stars * n_pre_stage3_cases
    if stage == "stage3":
        injection_seeds = max(1, funnel_config.stage3_injection_seeds)
        control_seeds = max(1, funnel_config.stage3_control_seeds)
        return n_validation_stars * (_N_INJECTED_CASES * injection_seeds + control_seeds)
    return None


def _resolve_totals(
    dataset_name: str, cache_dir: Path, funnel_config_path: Path
) -> tuple[int, int, FunnelConfig] | None:
    """Returns (n_dev_stars, n_validation_stars, funnel_config) for exact-totals progress bars, or
    None if the dataset manifest or funnel config can't be resolved -- callers must degrade to a
    live-count-only, indeterminate bar (a `Progress` task with `total=None`) rather than raise."""
    manifest_path = resolve_manifest_path(dataset_name, cache_dir)
    if not manifest_path.exists() or not Path(funnel_config_path).exists():
        return None
    try:
        manifest = DatasetManifest.load(manifest_path)
        funnel_config = load_funnel_config(funnel_config_path)
    except Exception:  # noqa: BLE001 -- malformed manifest/config, degrade rather than crash
        return None
    n_dev_stars = len(manifest.stars_in_split(SplitName.DEV))
    n_validation_stars = len(manifest.stars_in_split(SplitName.VALIDATION))
    return n_dev_stars, n_validation_stars, funnel_config


def _candidate_event_progress(db_path: Path, candidate_id: int) -> tuple[str | None, int]:
    """Returns (current_stage, n_events_at_that_stage) for one in-flight candidate, read straight
    from `evaluation_events` -- this is the LIVE mid-funnel signal; `candidate_metrics` (and
    therefore `load_candidates`' `last_stage`) is only written once a whole stage finishes, so it
    lags a full stage behind reality for a candidate that's still running."""
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        latest = conn.execute(
            "SELECT stage FROM evaluation_events WHERE candidate_id = ? ORDER BY id DESC LIMIT 1",
            (candidate_id,),
        ).fetchone()
        if latest is None:
            return None, 0
        stage = latest[0]
        count = conn.execute(
            "SELECT COUNT(*) FROM evaluation_events WHERE candidate_id = ? AND stage = ?",
            (candidate_id, stage),
        ).fetchone()[0]
        return stage, count
    finally:
        conn.close()


def _current_generation_display(run_summary: dict, gen_df, in_flight_df) -> str:
    """`generations_run` is only written once the whole run finishes, so it reads `None` for the
    entire duration of an in-progress run -- fall back to the generation actually being worked on
    right now (from in-flight candidates), or else the highest completed generation, so the header
    always reflects live progress instead of going blank until the run ends."""
    if run_summary["generations_run"] is not None:
        return str(run_summary["generations_run"])
    if not in_flight_df.empty:
        return f"{int(in_flight_df['generation'].max())} (running)"
    if not gen_df.empty:
        return str(int(gen_df["generation"].max()))
    return "0"


def _header_panel(run_summary: dict | None, gen_df, in_flight_df) -> Panel:
    if run_summary is None:
        body = "No `evolve` runs recorded yet in this database."
    else:
        generations_display = _current_generation_display(run_summary, gen_df, in_flight_df)
        body = (
            f"run [bold]{run_summary['run_id'][:12]}[/bold]  "
            f"dataset='{run_summary['dataset_name']}'  model={run_summary['model']}  "
            f"generations={generations_display}/{run_summary['generations_requested']}  "
            f"population={run_summary['population']}  "
            f"cost=${run_summary['total_cost_usd'] or 0.0:.4f}"
        )
        baseline_rows = gen_df[gen_df["generation"] == 0] if not gen_df.empty else gen_df
        if not baseline_rows.empty:
            baseline = baseline_rows.iloc[0]
            recall = baseline["champion_recall_score"]
            fpr = baseline["champion_fpr"]
            body += (
                f"\n[dim]baseline[/dim]  recall_score="
                f"{f'{recall:.3f}' if recall is not None else 'n/a'}  "
                f"fpr={f'{fpr:.3f}' if fpr is not None else 'n/a'}"
            )
    return Panel(body, title="transitforge watch", border_style=COLOR_ACCENT)


def _best_promotion_attempt_by_generation(promo_df) -> dict:
    """The strongest challenger attempted each generation (highest candidate_score), keyed by
    generation -- a generation with candidates that all crashed/timed out before reaching a
    promotion attempt (e.g. sandbox-rejected or ran out of the runtime budget) has no entry."""
    if promo_df.empty:
        return {}
    best = {}
    for gen, group in promo_df.groupby("generation"):
        scores = group["candidate_score"]
        if scores.notna().any():
            best[int(gen)] = group.loc[scores.idxmax()]
    return best


def _generations_table(gen_df, promo_df) -> Table:
    table = Table(title="Generations (vs. baseline)", expand=True)
    for col in ("gen", "best_candidate", "margin", "p_adj", "promoted", "candidates_tried"):
        table.add_column(col)
    body_rows = gen_df[gen_df["generation"] > 0] if not gen_df.empty else gen_df
    if body_rows.empty:
        table.add_row("-", "-", "-", "-", "-", "-")
        return table
    best_by_gen = _best_promotion_attempt_by_generation(promo_df)
    for _, row in body_rows.iterrows():
        gen = int(row["generation"])
        best = best_by_gen.get(gen)
        if best is None:
            best_candidate, margin_text, p_text = "-", "n/a", "n/a"
        else:
            best_candidate = str(int(best["candidate_id"]))
            margin = best["margin"]
            margin_text = f"{margin:+.3f}" if margin is not None else "n/a"
            p_value = (
                best["p_value_adjusted"]
                if "p_value_adjusted" in best.index and best["p_value_adjusted"] is not None
                else best["p_value"]
            )
            p_text = f"{p_value:.3f}" if p_value is not None else "n/a"
        promoted = bool(row["promoted"])
        table.add_row(
            str(gen),
            best_candidate,
            margin_text,
            p_text,
            "[green]yes[/green]" if promoted else "no",
            str(row["candidates_tried"]),
        )
    return table


_REJECTED_LINES_LIMIT = 5


def _rejected_candidates_lines(rejected_df) -> list[str]:
    """Compact, most-recent-first summary of candidates that never reached a promotion attempt
    (crashed, sandbox-rejected, or discarded before evaluation) -- otherwise these silently vanish
    from the live view (they're absent from both the Generations table's best-challenger column
    and the events feed once evaluation_events stops for that candidate)."""
    if rejected_df.empty:
        return []
    rows = rejected_df.tail(_REJECTED_LINES_LIMIT).iloc[::-1]
    lines = [f"[{COLOR_WARNING}]rejected[/{COLOR_WARNING}]"]
    for _, row in rows.iterrows():
        detail = f": {row['error']}" if row["error"] else ""
        lines.append(
            f"  gen{int(row['generation'])} cand={int(row['candidate_id'])} {row['status']}{detail}"
        )
    if len(rejected_df) > _REJECTED_LINES_LIMIT:
        lines.append(f"  ...and {len(rejected_df) - _REJECTED_LINES_LIMIT} earlier")
    return lines


def _build_progress() -> Progress:
    """Constructs a `Progress` instance whose only ever mutated via `add_task`/`update`/
    `remove_task` -- NEVER run as its own context manager (`with Progress() as progress:`) or via
    `.start()`/`.stop()`. Doing either would spin up Progress's own internal `Live` + refresh
    thread, which raises `rich.errors.LiveError: Only one live display may be active at once` the
    instant the caller's outer `Live` (driving the whole rendered `Group`) is also running. The
    single outer `Live` owns all rendering; this object is just a renderable it composes."""
    return Progress(
        TextColumn("[bold]slot {task.fields[slot]}[/bold] cand={task.fields[candidate_id]}"),
        TextColumn("{task.fields[stage]}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("{task.fields[note]}"),
    )


def _sync_progress_slots(
    progress: Progress,
    slot_state: dict[int, int | None],
    in_flight_ids: list[int],
    max_concurrent_candidates: int,
) -> list[str]:
    """Advances `slot_state`/`progress` one tick given the current set of `pending` candidate ids.
    Returns extra summary lines to render below the bars (currently just overflow, when more
    candidates are in flight than slots -- a mismatched `--max-concurrent-candidates` guess, not a
    crash condition).

    Slot assignment has no DB counterpart (no concept of "slot number" exists in the schema) --
    this is invented and kept stable across ticks purely for a readable display: a candidate still
    `pending` keeps its slot; a slot whose candidate is no longer `pending` frees up (its "just
    completed" tick is cosmetic and not separately tracked -- see the module-level note on
    accepted edge cases); a newly-`pending` candidate claims the lowest free slot. Inter-tick
    double-transitions (a slot's candidate finishes AND gets replaced within the same ~1s poll)
    are accepted as last-write-wins."""
    task_ids = {t.fields["slot"]: t.id for t in progress.tasks}
    still_in_flight = set(in_flight_ids)

    for slot, candidate_id in list(slot_state.items()):
        if candidate_id is not None and candidate_id not in still_in_flight:
            if slot in task_ids:
                progress.remove_task(task_ids[slot])
            slot_state[slot] = None

    assigned = {cid for cid in slot_state.values() if cid is not None}
    free_slots = [s for s in range(max_concurrent_candidates) if slot_state.get(s) is None]
    unassigned = [cid for cid in in_flight_ids if cid not in assigned]

    for candidate_id in unassigned:
        if not free_slots:
            break
        slot = free_slots.pop(0)
        slot_state[slot] = candidate_id

    extra_lines = []
    overflow = len(in_flight_ids) - max_concurrent_candidates
    if overflow > 0:
        extra_lines.append(
            f"+{overflow} more running (raise --max-concurrent-candidates to see them)"
        )
    return extra_lines


def _update_progress_task(
    progress: Progress,
    slot: int,
    candidate_id: int | None,
    stage: str | None,
    completed: int,
    total: int | None,
) -> None:
    task = next((t for t in progress.tasks if t.fields["slot"] == slot), None)
    fields = {
        "slot": slot,
        "candidate_id": candidate_id if candidate_id is not None else "-",
        "stage": stage or ("idle" if candidate_id is None else "starting..."),
        "note": "",
    }
    if task is None:
        progress.add_task("", total=total, completed=completed, **fields)
    else:
        progress.update(task.id, total=total, completed=completed, **fields)


def _events_feed(events_df) -> Table:
    table = Table(title="Recent evaluations", expand=True, show_lines=False)
    for col in ("candidate", "stage", "tic_id", "case", "status", "score", "runtime"):
        table.add_column(col)
    rows = events_df.tail(_EVENTS_FEED_ROWS) if not events_df.empty else events_df
    if rows.empty:
        table.add_row("-", "-", "-", "-", "-", "-", "-")
        return table
    for _, row in rows.iterrows():
        status = row["status"]
        status_style = {
            "exact": COLOR_CHAMPION,
            "harmonic": COLOR_ACCENT,
            "not_recovered": COLOR_NEUTRAL,
            "crashed": COLOR_WARNING,
        }.get(status)
        status_text = f"[{status_style}]{status}[/{status_style}]" if status_style else str(status)
        table.add_row(
            str(row["candidate_id"]),
            str(row["stage"]),
            str(row["tic_id"]),
            str(row["case_label"]),
            status_text,
            f"{row['score']:.3f}" if row["score"] is not None else "n/a",
            f"{row['elapsed_seconds']:.1f}s" if row["elapsed_seconds"] is not None else "n/a",
        )
    return table


def render(
    db_path: Path,
    run_id: str | None,
    cache_dir: Path,
    funnel_config_path: Path,
    progress: Progress,
    slot_state: dict[int, int | None],
    max_concurrent_candidates: int,
) -> Group:
    """Builds one frame of the live view. `progress`/`slot_state` are owned by the caller
    (`run_watch`) and mutated in place across ticks -- see `_build_progress`'s docstring for why
    `Progress` must never be (re)constructed as its own context manager here."""
    run_summary = queries.load_run_summary(db_path)
    gen_df = queries.load_generation_history(db_path, run_id)
    promo_df = queries.load_promotion_attempts(db_path, run_id)
    in_flight_df = queries.load_in_flight_candidates(db_path, run_id)
    rejected_df = queries.load_rejected_candidates(db_path, run_id)
    events_df = queries.load_recent_evaluation_events(db_path, run_id, since_id=0, limit=500)

    totals = None
    if run_summary is not None:
        totals = _resolve_totals(run_summary["dataset_name"], cache_dir, funnel_config_path)

    in_flight_ids = [int(i) for i in in_flight_df["id"]] if not in_flight_df.empty else []
    extra_lines = _sync_progress_slots(
        progress, slot_state, in_flight_ids, max_concurrent_candidates
    )

    for slot in range(max_concurrent_candidates):
        candidate_id = slot_state.get(slot)
        if candidate_id is None:
            _update_progress_task(progress, slot, None, None, 0, None)
            continue
        stage, completed = _candidate_event_progress(db_path, candidate_id)
        total = None
        if totals is not None and stage is not None:
            n_dev_stars, n_validation_stars, funnel_config = totals
            total = expected_stage_evaluations(
                funnel_config, n_dev_stars, n_validation_stars, stage
            )
        _update_progress_task(progress, slot, candidate_id, stage, completed, total)

    renderables = [
        _header_panel(run_summary, gen_df, in_flight_df),
        _generations_table(gen_df, promo_df),
    ]
    renderables.extend(_rejected_candidates_lines(rejected_df))
    renderables.append(progress)
    for line in extra_lines:
        renderables.append(f"[{COLOR_NEUTRAL}]{line}[/{COLOR_NEUTRAL}]")
    renderables.append(_events_feed(events_df))
    return Group(*renderables)


def run_watch(
    cache_dir: Path,
    funnel_config_path: Path,
    run_id: str | None,
    interval: float,
    max_concurrent_candidates: int,
) -> None:
    """Read-only live terminal view of an `evolve` invocation -- no LLM calls, no writes to
    evolve.db. Redraws in place (rich.Live) rather than using the alternate screen, so scrollback
    stays intact. Ctrl-C to exit."""
    db_path = resolve_db_path(cache_dir)
    console = Console()
    progress = _build_progress()
    slot_state: dict[int, int | None] = {}

    try:
        with Live(console=console, refresh_per_second=4) as live:
            while True:
                group = render(
                    db_path,
                    run_id,
                    cache_dir,
                    funnel_config_path,
                    progress,
                    slot_state,
                    max_concurrent_candidates,
                )
                live.update(group)
                time.sleep(interval)
    except KeyboardInterrupt:
        console.print("\n[dim]stopped watching[/dim]")

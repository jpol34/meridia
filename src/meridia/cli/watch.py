from __future__ import annotations

import sqlite3
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from meridia.dashboard import queries
from meridia.dashboard.data_sources import resolve_db_path, resolve_manifest_path
from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.splits import SplitName
from meridia.evaluation.benchmark import DEFAULT_CASES, CaseKind
from meridia.evolution.funnel import FunnelConfig, load_funnel_config
from meridia.evolution.run_health import TRUNCATION_RATE_FLAG

# Mirrors dashboard/theme.py's status palette (kept in sync by convention, not import) --
# dashboard/theme.py imports streamlit/altair at module level, both of which are in the
# `dashboard` optional-dependencies group, not this package's main dependencies. Importing it here
# would make `meridia watch` (a core CLI command) silently require the dashboard extra.
COLOR_CHAMPION = "#2E7D32"  # green -- promoted / current champion
COLOR_NEUTRAL = "#616161"  # gray -- rejected, not promoted / in-flight
COLOR_WARNING = "#C62828"  # red -- crashed / error
COLOR_ACCENT = "#1565C0"  # blue -- headers, secondary emphasis

# Semantics unchanged (easy/moderate/weak), but stated as an explicit kind test rather than
# `rp_rs is not None` -- Phase 5.5-F added a second non-injected case, so the old negation is no
# longer a safe proxy for "injected" anywhere in the codebase.
_N_INJECTED_CASES = sum(1 for c in DEFAULT_CASES if c.kind is CaseKind.INJECTED)
_CASE_LABEL_ORDER = [c.label for c in DEFAULT_CASES]
_STAGE_COLUMN_WIDTH = len("starting...")


def _side_by_side(
    left: RenderableType, right: RenderableType, ratios: tuple[int, int] = (1, 1)
) -> Table:
    """Pairs two renderables in one row to reclaim horizontal space that narrow, full-width blocks
    otherwise waste. Both sides must use border-embedded titles (i.e. `Panel(..., title=...)`, not
    a bare `Table(title=...)`) -- a `Table`'s title renders as a separate line above its box while
    a `Panel`'s title is embedded in the top border, so pairing a titled Table next to a titled
    Panel staggers their borders by one line (verified by rendering the actual pairs at several
    widths)."""
    grid = Table.grid(expand=True)
    grid.add_column(ratio=ratios[0])
    grid.add_column(ratio=ratios[1])
    grid.add_row(left, right)
    return grid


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
        total = n_validation_stars * (_N_INJECTED_CASES * injection_seeds + control_seeds)
        # Phase 5.5-F: the real_far sub-pass runs over its OWN star list (K DEV stars), not the
        # validation stars, so it cannot be folded into the term above -- it needs its own
        # `n_real_far_stars * 2` (two realizations per star). Without this the progress bar's
        # denominator undercounts and the stage reads as >100% complete.
        if funnel_config.real_far_enabled:
            # Clamped to the DEV split's actual size, mirroring `funnel.real_far_stars`, which
            # returns EVERY dev star when k >= len(dev) rather than raising or truncating. Using
            # the raw configured k would overcount the denominator on any dataset with fewer than
            # k dev stars, leaving the bar permanently short of 100%.
            total += min(funnel_config.real_far_n_stars, n_dev_stars) * 2
        return total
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


def _totals_unresolved_reason(dataset_name: str, cache_dir: Path, funnel_config_path: Path) -> str:
    """Only called when `_resolve_totals` returned None -- re-checks the same two inputs to name
    which one actually failed, since `_resolve_totals` collapses manifest-missing/funnel-config-
    missing/parse-error into a single None for its callers."""
    manifest_path = resolve_manifest_path(dataset_name, cache_dir)
    missing = []
    if not manifest_path.exists():
        missing.append(f"dataset manifest ({manifest_path})")
    if not Path(funnel_config_path).exists():
        missing.append(f"--funnel-config ({funnel_config_path})")
    if missing:
        return "not found: " + ", ".join(missing)
    return "failed to parse dataset manifest or funnel config"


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


def _candidate_recovery_summary(db_path: Path, candidate_ids: list[int]) -> dict[int, dict]:
    """Cumulative (all stages, every evaluation so far) recovery-status counts + score range for
    each given candidate -- a pattern the raw per-evaluation log can't show at a glance without
    mentally tallying rows (e.g. "every `weak` case not_recovered so far")."""
    if not candidate_ids:
        return {}
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        placeholders = ",".join("?" for _ in candidate_ids)
        rows = conn.execute(
            f"SELECT candidate_id, status, COUNT(*), MIN(score), MAX(score) "
            f"FROM evaluation_events WHERE candidate_id IN ({placeholders}) "
            f"GROUP BY candidate_id, status",
            candidate_ids,
        ).fetchall()
    finally:
        conn.close()
    summary: dict[int, dict] = {}
    for candidate_id, status, n, min_score, max_score in rows:
        entry = summary.setdefault(
            candidate_id, {"counts": {}, "min_score": None, "max_score": None, "n_total": 0}
        )
        entry["counts"][status or "pending"] = n
        entry["n_total"] += n
        if min_score is not None:
            entry["min_score"] = (
                min_score if entry["min_score"] is None else min(entry["min_score"], min_score)
            )
        if max_score is not None:
            entry["max_score"] = (
                max_score if entry["max_score"] is None else max(entry["max_score"], max_score)
            )
    return summary


def _candidate_summary_table(summary: dict[int, dict], candidate_ids: list[int]) -> Table:
    table = Table(expand=True)
    for col in (
        "candidate",
        "n_evals",
        "exact",
        "harmonic",
        "not_recovered",
        "crashed",
        "score_range",
    ):
        table.add_column(col)
    if not candidate_ids:
        table.add_row("-", "-", "-", "-", "-", "-", "-")
        return table
    for cid in candidate_ids:
        entry = summary.get(cid, {"counts": {}, "min_score": None, "max_score": None, "n_total": 0})
        counts = entry["counts"]
        score_range = (
            f"{entry['min_score']:.1f}–{entry['max_score']:.1f}"
            if entry["min_score"] is not None and entry["max_score"] is not None
            else "n/a"
        )
        table.add_row(
            str(cid),
            str(entry["n_total"]),
            f"[{COLOR_CHAMPION}]{counts.get('exact', 0)}[/{COLOR_CHAMPION}]",
            f"[{COLOR_ACCENT}]{counts.get('harmonic', 0)}[/{COLOR_ACCENT}]",
            f"[{COLOR_NEUTRAL}]{counts.get('not_recovered', 0)}[/{COLOR_NEUTRAL}]",
            f"[{COLOR_WARNING}]{counts.get('crashed', 0)}[/{COLOR_WARNING}]",
            score_range,
        )
    return table


def _candidate_case_recovery(db_path: Path, candidate_ids: list[int]) -> dict[int, dict]:
    """Cumulative (all stages so far) recovered/total counts per `(candidate, case_label)` --
    surfaces which *kind* of case a candidate keeps failing (e.g. "candidate 51 fails every `weak`
    case"), a pattern the flat `_candidate_summary_table` rollup can't show. `control` cases have
    no injection (`rp_rs=None` in `evaluation/benchmark.py`) and `funnel.py` always writes
    `status=None` for them -- there's no "recovered" concept, so control is tracked as a bare
    `n_total` with no recovered count, never a `recovered/total` ratio."""
    if not candidate_ids:
        return {}
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        placeholders = ",".join("?" for _ in candidate_ids)
        rows = conn.execute(
            f"SELECT candidate_id, case_label, status, COUNT(*) "
            f"FROM evaluation_events WHERE candidate_id IN ({placeholders}) "
            f"GROUP BY candidate_id, case_label, status",
            candidate_ids,
        ).fetchall()
    finally:
        conn.close()
    summary: dict[int, dict] = {}
    for candidate_id, case_label, status, n in rows:
        by_case = summary.setdefault(candidate_id, {})
        entry = by_case.setdefault(case_label, {"recovered": 0, "n_total": 0})
        entry["n_total"] += n
        if status in ("exact", "harmonic"):
            entry["recovered"] += n
    return summary


def _recovery_matrix_table(summary: dict[int, dict], candidate_ids: list[int]) -> Table:
    table = Table(expand=True)
    table.add_column("candidate")
    if not candidate_ids:
        table.add_column("case")
        table.add_row("-", "-")
        return table
    case_labels: list[str] = []
    for cid in candidate_ids:
        for label in summary.get(cid, {}):
            if label not in case_labels:
                case_labels.append(label)
    ordered = [label for label in _CASE_LABEL_ORDER if label in case_labels]
    ordered += sorted(label for label in case_labels if label not in _CASE_LABEL_ORDER)
    for label in ordered:
        table.add_column(label)
    if not ordered:
        table.add_column("case")
        for cid in candidate_ids:
            table.add_row(str(cid), "n/a")
        return table
    for cid in candidate_ids:
        by_case = summary.get(cid, {})
        cells = [str(cid)]
        for label in ordered:
            entry = by_case.get(label)
            if entry is None:
                cells.append("n/a")
            elif label == "control":
                cells.append(f"{entry['n_total']} runs")
            elif entry["recovered"] == 0 and entry["n_total"] > 0:
                cells.append(
                    f"[{COLOR_NEUTRAL}]{entry['recovered']}/{entry['n_total']}[/{COLOR_NEUTRAL}]"
                )
            else:
                cells.append(f"{entry['recovered']}/{entry['n_total']}")
        table.add_row(*cells)
    return table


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


def _live_cost_usd(db_path: Path, run_id: str) -> float:
    """`runs.total_cost_usd` is only written once, when the whole invocation finishes (same
    UPDATE as `finished_at`/`generations_run` -- see store.py's `finish_run`), so it reads as
    $0.0000 for the entire duration of a live run. Sum `llm_calls` directly instead -- it's written
    incrementally as each LLM call completes, so this is the actual live-accumulating total."""
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        row = conn.execute(
            "SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS total FROM llm_calls WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return float(row[0])
    finally:
        conn.close()


def _anomalous_null_status_count(db_path: Path, run_id: str) -> int:
    """Reuses run_health's verified predicate (injected-but-unclassified rows only, never bare
    `status IS NULL` -- see its docstring for why that would spuriously flag every legitimate
    control-case row)."""
    from meridia.evolution.run_health import count_anomalous_null_status

    conn = queries._connect(db_path)
    try:
        return count_anomalous_null_status(conn, run_id)
    finally:
        conn.close()


def _promotion_attempts_this_generation(promo_df, generation: int | None) -> int:
    """Distinguishes "0 challengers tested this generation" from "N tested, none won" -- both
    render identically in the generations table otherwise. `promo_df` is already loaded by
    `render()` for the generations table, reused here rather than a second query."""
    if generation is None or promo_df.empty:
        return 0
    return int((promo_df["generation"] == generation).sum())


def _candidates_dispatched_this_generation(
    db_path: Path, run_id: str, generation: int | None
) -> int:
    if generation is None:
        return 0
    conn = queries._connect(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM candidates WHERE run_id = ? AND generation = ?",
            (run_id, generation),
        ).fetchone()
        return int(row[0])
    finally:
        conn.close()


def _live_truncation_rate(db_path: Path, run_id: str, llm_max_output_tokens: int) -> float:
    from meridia.evolution.run_health import truncation_rate

    conn = queries._connect(db_path)
    try:
        return truncation_rate(conn, run_id, llm_max_output_tokens)
    finally:
        conn.close()


def _near_budget_slot_warnings(
    candidate_created_at: dict, max_candidate_runtime_seconds: float | None, threshold: float = 0.8
) -> list[str]:
    """Per in-flight candidate, warn once its live elapsed time crosses `threshold` (default 80%)
    of `max_candidate_runtime_seconds` -- gives visibility into a candidate about to hit
    `candidate_runtime_budget_exceeded` before it actually happens."""
    if not max_candidate_runtime_seconds:
        return []
    warnings = []
    now = datetime.now()
    for candidate_id, started_at in candidate_created_at.items():
        started = started_at.to_pydatetime() if hasattr(started_at, "to_pydatetime") else started_at
        elapsed = (now - started).total_seconds()
        proximity = elapsed / max_candidate_runtime_seconds
        if proximity >= threshold:
            warnings.append(
                f"candidate {candidate_id}: {proximity:.0%} of max_candidate_runtime_seconds"
            )
    return warnings


def _present(value) -> bool:
    """True for a real value; False for both `None` and pandas' float NaN (a missing DB value
    read back through a numeric-dtype DataFrame column comes back as NaN, not None) -- `x == x`
    is False only for NaN, so this needs no pandas import in a module that otherwise avoids one."""
    return value is not None and value == value


def _format_elapsed(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _header_panel(
    run_summary: dict | None,
    gen_df,
    in_flight_df,
    live_cost_usd: float,
    gen_elapsed_seconds: float | None,
    promo_df=None,
    n_running: int = 0,
    n_queued: int = 0,
    anomalous_null_status_count: int = 0,
    promotion_attempts_this_generation: int | None = None,
    candidates_dispatched_this_generation: int | None = None,
    truncation_rate: float | None = None,
    near_budget_warnings: list[str] | None = None,
    totals_unresolved_reason: str | None = None,
) -> Panel:
    if run_summary is None:
        body = "No `evolve` runs recorded yet in this database."
    else:
        generations_display = _current_generation_display(run_summary, gen_df, in_flight_df)
        body = (
            f"run [bold]{run_summary['run_id'][:12]}[/bold]  "
            f"dataset='{run_summary['dataset_name']}'  model={run_summary['model']}  "
            f"generations={generations_display}/{run_summary['generations_requested']}  "
            f"population={run_summary['population']}  "
            f"cost=${live_cost_usd:.4f}"
        )
        if gen_elapsed_seconds is not None:
            body += f"  gen_elapsed={_format_elapsed(gen_elapsed_seconds)}"
        if n_running or n_queued:
            # `n_queued` > 0 is expected (not a bug) once a resumed generation's orphan count
            # exceeds `population` -- every orphan still gets finished (see loop.py's "no cap on
            # orphans" resume behavior), it just can't all run at once against a fixed
            # max_concurrent_candidates thread pool.
            body += f"  candidates: {n_running} running, {n_queued} queued"
        if totals_unresolved_reason is not None:
            body += f"\n[dim]stage totals: unresolved -- {totals_unresolved_reason}[/dim]"
        baseline_rows = gen_df[gen_df["generation"] == 0] if not gen_df.empty else gen_df
        if not baseline_rows.empty:
            baseline = baseline_rows.iloc[0]
            recall = baseline["champion_recall_score"]
            pauc = baseline["champion_pauc"]
            body += (
                f"\n[dim]baseline[/dim]  recall_score="
                f"{f'{recall:.3f}' if recall is not None else 'n/a'}  "
                f"pauc={f'{pauc:.3f}' if pauc is not None else 'n/a'}"
            )
        promoted_rows = (
            promo_df[promo_df["promoted"].astype(bool)]
            if promo_df is not None and not promo_df.empty
            else None
        )
        if promoted_rows is not None and not promoted_rows.empty:
            last = promoted_rows.iloc[-1]
            f_before = last["champion_score_before"]
            f_after = last["candidate_score"]
            line = "\n[dim]last promotion:[/dim]"
            if _present(f_before) and _present(f_after):
                line += f"  F {f_before:.3f}->{f_after:.3f}"
            cand_pauc = last.get("pauc")
            champ_pauc = last.get("champion_pauc_before")
            # `pauc_regression_flagged` is stored as int 1/0/NULL; a missing value comes back as
            # NaN (not None) once mixed into a numeric pandas column, and bool(nan) is True -- an
            # explicit `== 1` avoids treating "not evaluated" as "flagged".
            flagged = last.get("pauc_regression_flagged") == 1
            if _present(cand_pauc) and _present(champ_pauc):
                delta_pp = (cand_pauc - champ_pauc) * 100
                line += f"  Δpauc {delta_pp:+.1f}pp"
            if flagged:
                line = f"[{COLOR_WARNING}]{line}  [FLAGGED][/{COLOR_WARNING}]"
            body += line
        if (
            promotion_attempts_this_generation is not None
            or candidates_dispatched_this_generation is not None
        ):
            body += "\n[dim]this generation:[/dim]"
            if candidates_dispatched_this_generation is not None:
                body += f"  {candidates_dispatched_this_generation} candidates dispatched"
            if promotion_attempts_this_generation is not None:
                body += f"  {promotion_attempts_this_generation} promotion attempts"
        if truncation_rate is not None and truncation_rate > 0:
            line = f"\n[dim]truncation rate:[/dim] {truncation_rate:.1%}"
            if truncation_rate > TRUNCATION_RATE_FLAG:
                line = f"[{COLOR_WARNING}]{line} [FLAGGED][/{COLOR_WARNING}]"
            body += line
        if anomalous_null_status_count > 0:
            body += (
                f"\n[{COLOR_WARNING}]anomalous NULL-status rows (excludes control cases): "
                f"{anomalous_null_status_count}[/{COLOR_WARNING}]"
            )
        if near_budget_warnings:
            body += (
                f"\n[{COLOR_WARNING}]near budget: "
                + "; ".join(near_budget_warnings)
                + (f"[/{COLOR_WARNING}]")
            )
    return Panel(body, title="meridia watch", border_style=COLOR_ACCENT)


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


def _relative_to_baseline_color(value: float | None, baseline: float | None) -> str | None:
    """`COLOR_CHAMPION` (green) if `value > baseline`, `COLOR_WARNING` (red) if not, `None` (no
    color) if either is unknown. Deliberately takes an explicit `baseline` per call site rather
    than a single shared baseline -- a promotion-attempt row's `margin` is an F(q)-fitness delta
    vs. that generation's champion (compare against 0.0), while a fallback row's raw
    `recall_score` is comparable to the raw BLS baseline recall (compare against
    `baseline_recall`) -- two different units, never the same threshold."""
    if value is None or baseline is None:
        return None
    return COLOR_CHAMPION if value > baseline else COLOR_WARNING


_GENERATIONS_LINES_LIMIT = 12


def _generations_table(
    gen_df,
    promo_df,
    running_generation: int | None,
    running_generation_best=None,
    best_finished_by_generation: dict[int, tuple[int, float]] | None = None,
) -> Table:
    """`running_generation`, when given, is the generation currently being worked on (per
    in-flight candidates). Its `generations` row is only written once the WHOLE population has
    finished and the promotion decision is made (loop.py: `insert_generation` runs after the
    ThreadPoolExecutor gathering every candidate's result) -- so in the live/common case,
    `running_generation` has NO matching row in `gen_df` yet, and the loop below never renders it
    at all. `running_generation_best`, when given as `(candidate_id, recall_score)`, synthesizes
    a provisional row from already-finished (non-rejected) candidates in that generation instead
    of leaving it invisible until it closes out. This is raw `recall_score`, deliberately NOT
    F(q) -- F(q) is only computed once the whole generation's results are gathered (same
    `insert_generation` timing), so it isn't available yet either; labeled "recall" to avoid
    conflating it with the metric that actually decides promotion (see fitness.py's docstring).

    `best_finished_by_generation` (from `queries.load_best_finished_candidate_by_generation`) is
    the same kind of fallback as `running_generation_best`, but for CLOSED-OUT generations: a
    generation whose candidates were all rejected before reaching a `promotion_attempts` row
    (e.g. every candidate crashed, or was score-rejected at stage2) otherwise has no
    `best_by_gen` entry and previously rendered a bare "-"/"n/a" even when real recall data
    existed for that generation.

    Tail-capped at `_GENERATIONS_LINES_LIMIT` (mirrors `_rejected_candidates_panel`'s existing
    truncation pattern) so this table's height stays bounded over a long run."""
    table = Table(title="Generations (vs. baseline)", expand=True)
    for col in ("gen", "best_candidate", "margin", "p_adj", "promoted", "candidates_tried"):
        table.add_column(col)
    body_rows = gen_df[gen_df["generation"] > 0] if not gen_df.empty else gen_df
    closed_out_gens = set(int(g) for g in body_rows["generation"]) if not body_rows.empty else set()
    if body_rows.empty and running_generation is None:
        table.add_row("-", "-", "-", "-", "-", "-")
        return table
    # Same raw recall_score baseline `_header_panel` shows in its own "baseline" line
    # (watch.py's header-panel body construction) -- recomputed here deliberately rather than
    # threaded through as a new param, since this function otherwise only takes dataframes/dicts.
    baseline_rows = gen_df[gen_df["generation"] == 0] if not gen_df.empty else gen_df
    baseline_recall = None
    if not baseline_rows.empty and baseline_rows.iloc[0]["champion_recall_score"] is not None:
        baseline_recall = float(baseline_rows.iloc[0]["champion_recall_score"])
    n_omitted = max(0, len(body_rows) - _GENERATIONS_LINES_LIMIT)
    body_rows = body_rows.tail(_GENERATIONS_LINES_LIMIT)
    best_by_gen = _best_promotion_attempt_by_generation(promo_df)
    best_finished_by_generation = best_finished_by_generation or {}
    if n_omitted:
        table.add_row(f"[dim]...and {n_omitted} earlier[/dim]", "", "", "", "", "")
    for _, row in body_rows.iterrows():
        gen = int(row["generation"])
        is_running = gen == running_generation
        best = best_by_gen.get(gen)
        if best is None:
            fallback = best_finished_by_generation.get(gen)
            if fallback is not None:
                cand_id, recall = fallback
                color = _relative_to_baseline_color(recall, baseline_recall)
                best_candidate = (
                    f"[{color}]{cand_id}[/{color}] [dim](recall={recall:.3f})[/dim]"
                    if color
                    else f"{cand_id} [dim](recall={recall:.3f})[/dim]"
                )
            else:
                best_candidate = "-"
            margin_text = "[dim]running[/dim]" if is_running else "n/a"
            p_text = "[dim]running[/dim]" if is_running else "n/a"
        else:
            margin = best["margin"]
            color = _relative_to_baseline_color(margin, 0.0) if margin is not None else None
            cand_text = str(int(best["candidate_id"]))
            best_candidate = f"[{color}]{cand_text}[/{color}]" if color else cand_text
            margin_text = f"{margin:+.3f}" if margin is not None else "n/a"
            p_value = (
                best["p_value_adjusted"]
                if "p_value_adjusted" in best.index and best["p_value_adjusted"] is not None
                else best["p_value"]
            )
            p_text = f"{p_value:.3f}" if p_value is not None else "n/a"
        promoted = bool(row["promoted"])
        promoted_text = "[green]yes[/green]" if promoted else "no"
        if is_running:
            promoted_text = "[dim](running)[/dim]"
        table.add_row(
            str(gen),
            best_candidate,
            margin_text,
            p_text,
            promoted_text,
            str(row["candidates_tried"]),
        )
    if running_generation is not None and running_generation not in closed_out_gens:
        if running_generation_best is not None:
            cand_id, recall = running_generation_best
            color = _relative_to_baseline_color(recall, baseline_recall)
            cand_text = f"[{color}]{cand_id}[/{color}]" if color else str(cand_id)
            best_candidate = f"{cand_text} [dim](recall={recall:.3f})[/dim]"
        else:
            best_candidate = "[dim]none finished yet[/dim]"
        table.add_row(
            str(running_generation),
            best_candidate,
            "[dim]running[/dim]",
            "[dim]running[/dim]",
            "[dim](running)[/dim]",
            "-",
        )
    return table


_REJECTED_LINES_LIMIT = 3
_REJECTED_ERROR_MAX_CHARS = 88


def _one_line_error(error: str) -> str:
    """First line only, hard-truncated -- multi-line tracebacks (e.g. a pydantic ValidationError's
    multi-paragraph message) otherwise blow past the panel width and break the scan pattern,
    wrapping mid-sentence across several unrelated-looking lines."""
    first_line = error.strip().splitlines()[0] if error.strip() else ""
    if len(first_line) > _REJECTED_ERROR_MAX_CHARS:
        return first_line[: _REJECTED_ERROR_MAX_CHARS - 1] + "…"
    return first_line


def _rejected_candidates_panel(rejected_df) -> Panel:
    """Compact, most-recent-first summary of candidates that never reached a promotion attempt
    (crashed, sandbox-rejected, or discarded before evaluation) -- otherwise these silently vanish
    from the live view (they're absent from both the Generations table's best-challenger column
    and the events feed once evaluation_events stops for that candidate)."""
    if rejected_df.empty:
        body = "[dim]none yet[/dim]"
    else:
        rows = rejected_df.tail(_REJECTED_LINES_LIMIT).iloc[::-1]
        lines = []
        for _, row in rows.iterrows():
            if row["error"]:
                detail = f": {_one_line_error(row['error'])}"
            elif _present(row.get("fitness")):
                # Passed the funnel but scored below the champion, so never became a promotion
                # challenger -- the common case, previously rendered with zero information past
                # the status.
                detail = f" F={row['fitness']:.3f}"
            else:
                detail = ""
            lines.append(
                f"gen{int(row['generation'])} cand={int(row['candidate_id'])} "
                f"{row['status']}{detail}"
            )
        if len(rejected_df) > _REJECTED_LINES_LIMIT:
            lines.append(f"[dim]...and {len(rejected_df) - _REJECTED_LINES_LIMIT} earlier[/dim]")
        body = "\n".join(lines)
    return Panel(body, title="Rejected candidates", border_style=COLOR_WARNING, title_align="left")


class _BlankWhenIdle(ProgressColumn):
    """Delegates to `inner` for an active slot, renders nothing for an idle one (candidate_id is
    None/"-") -- keeps `_build_progress`'s single shared-columns Progress instance (required, see
    its own docstring on why Progress can't be reconstructed per-task) while giving idle rows a
    plain "slot N  idle" line instead of a pulsing 0/? bar + ticking clock that reads as stuck."""

    def __init__(self, inner: ProgressColumn) -> None:
        super().__init__()
        self.inner = inner

    def render(self, task):
        if task.fields.get("candidate_id") in (None, "-"):
            return Text("")
        return self.inner.render(task)


class _PaceColumn(ProgressColumn):
    """Evals/sec for a slot's current stage, from Progress's own per-task speed tracking
    (`task.speed`) rather than a hand-rolled completed/elapsed formula -- avoids conflating the
    current-stage `completed` count (from `_candidate_event_progress`, scoped to whichever stage
    is currently running) with the candidate's whole-lifetime start time (`candidates.created_at`,
    fed into `task.start_time`). Note: a stage transition resets `completed` toward 0, which skews
    `task.speed` for up to its internal ~30s sampling window before self-correcting -- a brief,
    self-healing wobble, not a bug to chase further."""

    def render(self, task):
        if task.speed is None:
            return Text("")
        return Text(f"{task.speed:.1f}/s", style="dim")


def _build_progress() -> Progress:
    """Constructs a `Progress` instance whose only ever mutated via `add_task`/`update`/
    `remove_task` -- NEVER run as its own context manager (`with Progress() as progress:`) or via
    `.start()`/`.stop()`. Doing either would spin up Progress's own internal `Live` + refresh
    thread, which raises `rich.errors.LiveError: Only one live display may be active at once` the
    instant the caller's outer `Live` (driving the whole rendered `Group`) is also running. The
    single outer `Live` owns all rendering; this object is just a renderable it composes.

    Several columns are wrapped in `_BlankWhenIdle` so an idle slot renders a plain "slot N  idle"
    line instead of a pulsing indeterminate bar + ticking clock that reads as a stuck candidate."""
    return Progress(
        TextColumn("[bold]slot {task.fields[slot]}[/bold] cand={task.fields[candidate_id]}"),
        TextColumn("{task.fields[stage]}"),
        # pulse_style dimmed from rich's flashing default -- an indeterminate-total slot (the "?"
        # in "72/?") otherwise strobes at refresh_per_second, hard on the eyes over a long slot.
        # complete_style/finished_style overridden too: rich's own defaults are a reddish magenta
        # for "in progress" and green for "finished", which reads as every running candidate being
        # in an error state. Neutral blue in-progress, green only once a stage actually completes.
        _BlankWhenIdle(
            BarColumn(
                pulse_style="grey37", complete_style=COLOR_ACCENT, finished_style=COLOR_CHAMPION
            )
        ),
        _BlankWhenIdle(MofNCompleteColumn()),
        _BlankWhenIdle(TimeElapsedColumn()),
        _BlankWhenIdle(TimeRemainingColumn()),
        _BlankWhenIdle(_PaceColumn()),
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
            f"+{overflow} queued behind the visible slots (waiting for a free slot; a resumed "
            "generation with more orphaned candidates than population can legitimately exceed "
            "max_concurrent_candidates -- only that many run at once)"
        )
    return extra_lines


def _update_progress_task(
    progress: Progress,
    slot: int,
    candidate_id: int | None,
    stage: str | None,
    completed: int,
    total: int | None,
    started_at: datetime | None = None,
) -> None:
    """`started_at`, when given, is `candidates.created_at` for `candidate_id` -- a real
    DB-persisted timestamp. Without it, a freshly `add_task`-ed task defaults its `start_time` to
    "now" (rich's own `Progress.add_task(start=True)` behavior), so the `TimeElapsedColumn` shown
    for each slot would read as time-since-this-`watch`-process-first-noticed-the-candidate rather
    than the candidate's true running time -- the same session-local-timer bug fixed for
    `gen_elapsed` in `render`, but here it also fires on losing and regaining a slot's task (e.g. a
    slot briefly reassigned) within a single still-running `watch` process, not just on restart."""
    task = next((t for t in progress.tasks if t.fields["slot"] == slot), None)
    stage_text = stage or ("idle" if candidate_id is None else "starting...")
    fields = {
        "slot": slot,
        "candidate_id": candidate_id if candidate_id is not None else "-",
        # Left-justified to the longest real value ("starting...", 11 chars) so the bar's start
        # position doesn't shift as Rich recalculates column width tick-to-tick while a slot
        # cycles through "idle" -> "starting..." -> "stage1"/"stage2"/"stage3".
        "stage": stage_text.ljust(_STAGE_COLUMN_WIDTH),
    }
    if task is None:
        task_id = progress.add_task("", total=total, completed=completed, **fields)
        if started_at is not None:
            new_task = next(t for t in progress.tasks if t.id == task_id)
            new_task.start_time = (
                progress.get_time() - (datetime.now() - started_at).total_seconds()
            )
    else:
        progress.update(task.id, total=total, completed=completed, **fields)


def render(
    db_path: Path,
    run_id: str | None,
    cache_dir: Path,
    funnel_config_path: Path,
    progress: Progress,
    slot_state: dict[int, int | None],
    max_concurrent_candidates: int,
    llm_max_output_tokens: int | None = None,
    max_candidate_runtime_seconds: float | None = None,
) -> Group:
    """Builds one frame of the live view. `progress`/`slot_state` are owned by the caller
    (`run_watch`) and mutated in place across ticks -- see `_build_progress`'s docstring for why
    `Progress` must never be (re)constructed as its own context manager here. Generation elapsed
    time is derived from `candidates.created_at` (the earliest in-flight candidate for the running
    generation), a real DB-persisted wall-clock timestamp -- a prior version tracked this with an
    in-process `time.monotonic()` dict instead, which reset to 0 every time `watch` itself was
    restarted, silently understating elapsed time on every restart rather than reflecting the
    generation's true start.

    No longer renders the per-event "Activity feed" table that used to sit below `chrome`: sizing
    it to whatever vertical space chrome left over (via a render-and-measure pass) kept producing
    reported strobing/cut-off on real terminals even after two attempted fixes (see PR #15, #16
    history), so the section was dropped entirely rather than chased further. The recovery matrix
    and candidate summary panels above already surface the same underlying data (aggregated) --
    only the raw per-`tic_id` chronological log is gone."""
    run_summary = queries.load_run_summary(db_path)
    gen_df = queries.load_generation_history(db_path, run_id)
    promo_df = queries.load_promotion_attempts(db_path, run_id)
    in_flight_df = queries.load_in_flight_candidates(db_path, run_id)
    rejected_df = queries.load_rejected_candidates(db_path, run_id)

    totals = None
    totals_unresolved_reason = None
    if run_summary is not None:
        totals = _resolve_totals(run_summary["dataset_name"], cache_dir, funnel_config_path)
        if totals is None:
            totals_unresolved_reason = _totals_unresolved_reason(
                run_summary["dataset_name"], cache_dir, funnel_config_path
            )

    in_flight_ids = [int(i) for i in in_flight_df["id"]] if not in_flight_df.empty else []
    extra_lines = _sync_progress_slots(
        progress, slot_state, in_flight_ids, max_concurrent_candidates
    )
    candidate_created_at = (
        pd.to_datetime(in_flight_df.set_index("id")["created_at"]).to_dict()
        if not in_flight_df.empty
        else {}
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
        started_at = candidate_created_at.get(candidate_id)
        if started_at is not None:
            started_at = started_at.to_pydatetime()
        _update_progress_task(progress, slot, candidate_id, stage, completed, total, started_at)

    running_generation = None
    running_generation_best = None
    gen_elapsed_seconds = None
    if not in_flight_df.empty:
        running_generation = int(in_flight_df["generation"].max())
        gen_started_at = pd.to_datetime(in_flight_df["created_at"]).min()
        gen_elapsed_seconds = (datetime.now() - gen_started_at.to_pydatetime()).total_seconds()
        if run_id is not None:
            running_generation_best = queries.load_running_generation_best(
                db_path, run_id, running_generation
            )

    live_cost_usd = _live_cost_usd(db_path, run_summary["run_id"]) if run_summary else 0.0
    n_running = min(len(in_flight_ids), max_concurrent_candidates)
    n_queued = max(0, len(in_flight_ids) - max_concurrent_candidates)

    anomalous_null_status_count = 0
    promotion_attempts_this_generation = None
    candidates_dispatched_this_generation = None
    truncation_rate_value = None
    near_budget_warnings: list[str] = []
    best_finished_by_generation: dict[int, tuple[int, float]] = {}
    if run_summary is not None:
        resolved_run_id = run_summary["run_id"]
        best_finished_by_generation = queries.load_best_finished_candidate_by_generation(
            db_path, resolved_run_id
        )
        anomalous_null_status_count = _anomalous_null_status_count(db_path, resolved_run_id)
        if llm_max_output_tokens is not None:
            truncation_rate_value = _live_truncation_rate(
                db_path, resolved_run_id, llm_max_output_tokens
            )
        if running_generation is not None:
            promotion_attempts_this_generation = _promotion_attempts_this_generation(
                promo_df, running_generation
            )
            candidates_dispatched_this_generation = _candidates_dispatched_this_generation(
                db_path, resolved_run_id, running_generation
            )
        near_budget_warnings = _near_budget_slot_warnings(
            candidate_created_at, max_candidate_runtime_seconds
        )

    live_panel_body = (
        Group(progress, *(f"[{COLOR_NEUTRAL}]{line}[/{COLOR_NEUTRAL}]" for line in extra_lines))
        if extra_lines
        else progress
    )

    # Same candidates as the "Live candidates" slots, in slot order -- the summary table is a
    # rollup of exactly what's currently running, not a separate/older set of candidates.
    summary_candidate_ids = [
        slot_state[s] for s in range(max_concurrent_candidates) if slot_state.get(s) is not None
    ]
    recovery_summary = _candidate_recovery_summary(db_path, summary_candidate_ids)
    case_recovery_summary = _candidate_case_recovery(db_path, summary_candidate_ids)

    chrome = Group(
        _side_by_side(
            _header_panel(
                run_summary,
                gen_df,
                in_flight_df,
                live_cost_usd,
                gen_elapsed_seconds,
                promo_df,
                n_running,
                n_queued,
                anomalous_null_status_count,
                promotion_attempts_this_generation,
                candidates_dispatched_this_generation,
                truncation_rate_value,
                near_budget_warnings,
                totals_unresolved_reason,
            ),
            _rejected_candidates_panel(rejected_df),
            ratios=(1, 1),
        ),
        _generations_table(
            gen_df,
            promo_df,
            running_generation,
            running_generation_best,
            best_finished_by_generation,
        ),
        _side_by_side(
            Panel(
                live_panel_body,
                title="Live candidates",
                border_style=COLOR_ACCENT,
                title_align="left",
            ),
            Panel(
                _candidate_summary_table(recovery_summary, summary_candidate_ids),
                title="Candidate summary (cumulative, all stages so far)",
                border_style=COLOR_ACCENT,
                title_align="left",
            ),
            ratios=(2, 3),
        ),
        Panel(
            _recovery_matrix_table(case_recovery_summary, summary_candidate_ids),
            title="Recovery by case type (cumulative, all stages so far)",
            border_style=COLOR_ACCENT,
            title_align="left",
        ),
    )
    return Group(chrome)


def run_watch(
    cache_dir: Path,
    funnel_config_path: Path,
    run_id: str | None,
    interval: float,
    max_concurrent_candidates: int,
    budgets_config_path: Path = Path("configs/budgets.yaml"),
) -> None:
    """Read-only live terminal view of an `evolve` invocation -- no LLM calls, no writes to
    evolve.db. Redraws in place (rich.Live) rather than using the alternate screen, so scrollback
    stays intact. Ctrl-C to exit."""
    db_path = resolve_db_path(cache_dir)
    console = Console()
    progress = _build_progress()
    slot_state: dict[int, int | None] = {}

    llm_max_output_tokens = None
    max_candidate_runtime_seconds = None
    if budgets_config_path.exists():
        from meridia.evolution.budgets import load_budgets

        budgets = load_budgets(budgets_config_path)
        llm_max_output_tokens = budgets.llm_max_output_tokens
        max_candidate_runtime_seconds = budgets.max_candidate_runtime_seconds

    try:
        with Live(console=console, refresh_per_second=2) as live:
            while True:
                group = render(
                    db_path,
                    run_id,
                    cache_dir,
                    funnel_config_path,
                    progress,
                    slot_state,
                    max_concurrent_candidates,
                    llm_max_output_tokens,
                    max_candidate_runtime_seconds,
                )
                live.update(group)
                time.sleep(interval)
    except KeyboardInterrupt:
        console.print("\n[dim]stopped watching[/dim]")

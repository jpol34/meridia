"""Phase 1 clean-arm A/B comparator (docs/phase1_plan_draft.md Section 4.3/4.4). Computes the
plan's guardrail metrics for two runs side by side, a pass/fail per guardrail, the Phase 1 primary
metric (median `candidate_metrics.pauc` over stage3-passing candidates) and secondaries, and a
final go/no-go per the plan's resolved rule: "no guardrail breach AND no primary-metric
regression" (NOT "primary metric must rise" -- see docs/phase1_plan_draft.md's "Judgment calls
resolved" section; an n=1 clean-arm run can't resolve a rise, only a clear regression).

Run A and run B may live in the same DB file or two different DB files -- `EvolutionStore`/the
dashboard queries scope every read by `run_id`, and nothing in this schema prevents two runs from
sharing one `evolve.db` (the whole point of the DB being a persistent, multi-invocation store), so
`--db` (one shared file) and `--db-a`/`--db-b` (two separate files, e.g. two clean-arm state-asset
downloads pulled to different local paths, see docs/phase1_measurement_gate.md) are both
supported; the two DB-file arguments are mutually exclusive with `--db`.

Guardrail simplifications (documented, not silently applied):
  - "cache_hit_rate not worse than arm A by more than the population>concurrency loss
    render_prompt_snapshot.py predicted" is simplified to "not worse than arm A's rate minus a
    configurable tolerance" (`--cache-hit-tolerance-pp`, default 5 percentage points) -- wiring
    the exact cross-reference to a specific render_prompt_snapshot.py invocation's predicted loss
    automatically was judged impractical for this tool (that prediction is qualitative, see
    render_prompt_snapshot.py's `describe_population_concurrency_effect`); this default tolerance
    is a reasonable-magnitude stand-in a human can override per-gate.
  - "mean input cost/call" recomputes input-only cost per call (see
    `run_health.py::mean_input_cost_per_call`) rather than reading `llm_calls.estimated_cost_usd`
    directly (which mixes input+output) -- consistent with `mean_output_tokens_per_call` guarding
    the output side separately.

Usage:
    .venv/Scripts/python.exe scripts/compare_runs.py RUN_A RUN_B --db experiments/evolve.db
    .venv/Scripts/python.exe scripts/compare_runs.py RUN_A RUN_B --db-a armA.db --db-b armB.db
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml

from meridia.dashboard.queries import _connect
from meridia.evolution.run_health import (
    _cache_hit_rate as cache_hit_rate,
)
from meridia.evolution.run_health import (
    distinct_signatures_admitted,
    intra_generation_signature_distinctness,
    intra_generation_source_distinctness,
    mean_input_cost_per_call,
    mean_output_tokens_per_call,
    mean_pauc_stage3_passing,
    median_pauc_stage3_passing,
    parse_failure_rate,
    stage0_rejection_rate,
    stage3_reach_rate,
    truncation_rate,
)

DEFAULT_COST_TOLERANCE_PCT = 15.0
DEFAULT_CACHE_HIT_TOLERANCE_PP = 0.05  # 5 percentage points, expressed as a fraction


@dataclass(frozen=True)
class RunMetrics:
    run_id: str
    mean_input_cost_per_call: float | None
    mean_output_tokens_per_call: float | None
    truncation_rate: float
    cache_hit_rate: float | None
    parse_failure_rate: float | None
    stage0_rejection_rate: float | None
    median_pauc_stage3_passing: float | None
    mean_pauc_stage3_passing: float | None
    distinct_signatures_admitted: int
    stage3_reach_rate: float | None
    # Track A (docs/ROADMAP.md Phase 2.1-2.3): the Phase 2 primary metric -- see
    # run_health.py::intra_generation_source_distinctness's docstring. Reported as secondaries
    # here (not wired into `evaluate_guardrails`/`overall_verdict`, which remain Phase 1's
    # pAUC-based go/no-go -- Track A's own live A/B gate is a separate, not-yet-run measurement
    # pass per docs/phase2_plan.md, and changing Phase 1's already-locked-in gate formula is out
    # of this metric-plumbing PR's scope).
    # Defaulted to None (unlike every other field on this frozen dataclass) so existing
    # `RunMetrics(...)` construction sites -- including this module's own tests, predating these
    # two fields -- don't need updating just to keep constructing a valid instance.
    intra_generation_source_distinctness: float | None = None
    intra_generation_signature_distinctness: float | None = None


def compute_run_metrics(
    db_path: Path, run_id: str, pricing: dict, llm_max_output_tokens: int
) -> RunMetrics:
    """All-read-only-connection computation (see run_health.py's own rationale for never opening
    a write-capable EvolutionStore here) of every field `evaluate_guardrails`/the primary-metric
    report needs for one run."""
    conn = _connect(db_path)
    try:
        return RunMetrics(
            run_id=run_id,
            mean_input_cost_per_call=mean_input_cost_per_call(conn, run_id, pricing),
            mean_output_tokens_per_call=mean_output_tokens_per_call(conn, run_id),
            truncation_rate=truncation_rate(conn, run_id, llm_max_output_tokens),
            cache_hit_rate=cache_hit_rate(conn, run_id),
            parse_failure_rate=parse_failure_rate(conn, run_id),
            stage0_rejection_rate=stage0_rejection_rate(conn, run_id),
            median_pauc_stage3_passing=median_pauc_stage3_passing(conn, run_id),
            mean_pauc_stage3_passing=mean_pauc_stage3_passing(conn, run_id),
            distinct_signatures_admitted=distinct_signatures_admitted(conn, run_id),
            stage3_reach_rate=stage3_reach_rate(conn, run_id),
            intra_generation_source_distinctness=intra_generation_source_distinctness(conn, run_id),
            intra_generation_signature_distinctness=intra_generation_signature_distinctness(
                conn, run_id
            ),
        )
    finally:
        conn.close()


@dataclass(frozen=True)
class GuardrailResult:
    name: str
    passed: bool
    detail: str


def evaluate_guardrails(
    a: RunMetrics,
    b: RunMetrics,
    *,
    cost_tolerance_pct: float = DEFAULT_COST_TOLERANCE_PCT,
    cache_hit_tolerance_pp: float = DEFAULT_CACHE_HIT_TOLERANCE_PP,
) -> list[GuardrailResult]:
    """Section 4.3's five guardrails, in the plan's order. A guardrail with insufficient data in
    either arm (a None metric) is reported PASSED with an "insufficient data" detail rather than
    failed -- an absent metric is not evidence of a regression, and a guardrail can't veto a gate
    over data it doesn't have."""
    results: list[GuardrailResult] = []

    if a.mean_input_cost_per_call is None or b.mean_input_cost_per_call is None:
        results.append(
            GuardrailResult("mean input cost/call (<=+15% vs A)", True, "insufficient data")
        )
    elif a.mean_input_cost_per_call == 0:
        results.append(
            GuardrailResult(
                "mean input cost/call (<=+15% vs A)", True, "arm A cost is $0 -- ratio undefined"
            )
        )
    else:
        pct = (
            (b.mean_input_cost_per_call - a.mean_input_cost_per_call)
            / a.mean_input_cost_per_call
            * 100.0
        )
        passed = pct <= cost_tolerance_pct
        results.append(
            GuardrailResult(
                f"mean input cost/call (<=+{cost_tolerance_pct:.0f}% vs A)",
                passed,
                f"A=${a.mean_input_cost_per_call:.5f} B=${b.mean_input_cost_per_call:.5f} "
                f"({pct:+.1f}%)",
            )
        )

    if a.mean_output_tokens_per_call is None or b.mean_output_tokens_per_call is None:
        results.append(
            GuardrailResult("mean output tokens/call (not worse)", True, "insufficient data")
        )
    else:
        passed = b.mean_output_tokens_per_call <= a.mean_output_tokens_per_call
        results.append(
            GuardrailResult(
                "mean output tokens/call (not worse)",
                passed,
                f"A={a.mean_output_tokens_per_call:.1f} B={b.mean_output_tokens_per_call:.1f}",
            )
        )

    passed = b.truncation_rate <= a.truncation_rate
    results.append(
        GuardrailResult(
            "truncation rate (not worse)",
            passed,
            f"A={a.truncation_rate:.1%} B={b.truncation_rate:.1%}",
        )
    )

    if a.parse_failure_rate is None or b.parse_failure_rate is None:
        results.append(GuardrailResult("parse-failure rate (not worse)", True, "insufficient data"))
    else:
        passed = b.parse_failure_rate <= a.parse_failure_rate
        results.append(
            GuardrailResult(
                "parse-failure rate (not worse)",
                passed,
                f"A={a.parse_failure_rate:.1%} B={b.parse_failure_rate:.1%}",
            )
        )

    if a.stage0_rejection_rate is None or b.stage0_rejection_rate is None:
        results.append(
            GuardrailResult("stage0 rejection rate (not worse)", True, "insufficient data")
        )
    else:
        passed = b.stage0_rejection_rate <= a.stage0_rejection_rate
        results.append(
            GuardrailResult(
                "stage0 rejection rate (not worse)",
                passed,
                f"A={a.stage0_rejection_rate:.1%} B={b.stage0_rejection_rate:.1%}",
            )
        )

    if a.cache_hit_rate is None or b.cache_hit_rate is None:
        results.append(
            GuardrailResult(
                f"cache hit rate (not worse than A by more than "
                f"{cache_hit_tolerance_pp:.0%}pp, simplified -- see module docstring)",
                True,
                "insufficient data",
            )
        )
    else:
        passed = (a.cache_hit_rate - b.cache_hit_rate) <= cache_hit_tolerance_pp
        results.append(
            GuardrailResult(
                f"cache hit rate (not worse than A by more than "
                f"{cache_hit_tolerance_pp:.0%}pp, simplified -- see module docstring)",
                passed,
                f"A={a.cache_hit_rate:.1%} B={b.cache_hit_rate:.1%}",
            )
        )

    return results


@dataclass(frozen=True)
class GoNoGo:
    go: bool
    reason: str


def overall_verdict(guardrails: list[GuardrailResult], a: RunMetrics, b: RunMetrics) -> GoNoGo:
    """docs/phase1_plan_draft.md section 4.4's rule: "no guardrail breach AND no primary-metric
    regression" -- NOT "primary metric rises" (measurement power at n=1 can't resolve a rise, see
    the plan's "Judgment calls resolved" section). A primary metric that can't be computed for
    either arm (no stage3-passing candidates) is a no-go on insufficient data, not a pass-by-
    default."""
    breaches = [g for g in guardrails if not g.passed]
    if breaches:
        names = ", ".join(g.name for g in breaches)
        return GoNoGo(False, f"guardrail breach: {names}")
    if a.median_pauc_stage3_passing is None or b.median_pauc_stage3_passing is None:
        return GoNoGo(
            False,
            "no guardrail breach, but primary metric (median pauc, stage3-passing) is "
            "undefined for at least one arm -- insufficient data to call a go",
        )
    if b.median_pauc_stage3_passing < a.median_pauc_stage3_passing:
        return GoNoGo(
            False,
            f"no guardrail breach, but primary metric regressed: A="
            f"{a.median_pauc_stage3_passing:.3f} B={b.median_pauc_stage3_passing:.3f}",
        )
    return GoNoGo(
        True,
        f"no guardrail breach; primary metric A={a.median_pauc_stage3_passing:.3f} "
        f"B={b.median_pauc_stage3_passing:.3f} (not a regression)",
    )


def format_report(
    a: RunMetrics, b: RunMetrics, guardrails: list[GuardrailResult], verdict: GoNoGo
) -> str:
    lines = [f"Compare runs: A={a.run_id!r} vs B={b.run_id!r}", "", "Guardrails:"]
    for g in guardrails:
        status = "PASS" if g.passed else "FAIL"
        lines.append(f"  [{status}] {g.name} -- {g.detail}")
    lines.append("")
    lines.append("Primary metric (median candidate_metrics.pauc, stage3-passing candidates):")

    def _fmt(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "n/a"

    delta = (
        b.median_pauc_stage3_passing - a.median_pauc_stage3_passing
        if a.median_pauc_stage3_passing is not None and b.median_pauc_stage3_passing is not None
        else None
    )
    lines.append(
        f"  A={_fmt(a.median_pauc_stage3_passing)} B={_fmt(b.median_pauc_stage3_passing)} "
        f"delta={_fmt(delta)}"
    )
    lines.append("")
    lines.append("Secondaries:")
    lines.append(
        f"  distinct signatures admitted: A={a.distinct_signatures_admitted} "
        f"B={b.distinct_signatures_admitted}"
    )
    lines.append(
        f"  stage3 reach rate: A={_fmt(a.stage3_reach_rate)} B={_fmt(b.stage3_reach_rate)}"
    )
    lines.append(
        f"  mean stage3 pauc: A={_fmt(a.mean_pauc_stage3_passing)} "
        f"B={_fmt(b.mean_pauc_stage3_passing)}"
    )
    lines.append(
        "  intra-generation source distinctness: "
        f"A={_fmt(a.intra_generation_source_distinctness)} "
        f"B={_fmt(b.intra_generation_source_distinctness)}"
    )
    lines.append(
        "  intra-generation signature distinctness: "
        f"A={_fmt(a.intra_generation_signature_distinctness)} "
        f"B={_fmt(b.intra_generation_signature_distinctness)}"
    )
    lines.append("")
    lines.append(f"VERDICT: {'GO' if verdict.go else 'NO-GO'} -- {verdict.reason}")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_id_a", help="Arm A run_id")
    parser.add_argument("run_id_b", help="Arm B run_id")
    parser.add_argument("--db", type=Path, help="Single DB shared by both runs")
    parser.add_argument(
        "--db-a", type=Path, help="DB file for run A (mutually exclusive with --db)"
    )
    parser.add_argument(
        "--db-b", type=Path, help="DB file for run B (mutually exclusive with --db)"
    )
    parser.add_argument("--pricing-config", type=Path, default=Path("configs/llm_pricing.yaml"))
    parser.add_argument("--budgets-config", type=Path, default=Path("configs/budgets.yaml"))
    parser.add_argument(
        "--cost-tolerance-pct",
        type=float,
        default=DEFAULT_COST_TOLERANCE_PCT,
        help="Guardrail: max allowed %% increase in mean input cost/call, B vs A",
    )
    parser.add_argument(
        "--cache-hit-tolerance-pp",
        type=float,
        default=DEFAULT_CACHE_HIT_TOLERANCE_PP,
        help="Guardrail: max allowed drop in cache_hit_rate, B vs A, as a fraction (0.05 = 5pp)",
    )
    args = parser.parse_args()
    if args.db and (args.db_a or args.db_b):
        parser.error("--db is mutually exclusive with --db-a/--db-b")
    if not args.db and not (args.db_a and args.db_b):
        parser.error("pass either --db, or both --db-a and --db-b")
    return args


def main() -> None:
    args = _parse_args()
    pricing = yaml.safe_load(args.pricing_config.read_text())["models"]
    budgets = yaml.safe_load(args.budgets_config.read_text())
    llm_max_output_tokens = int(budgets.get("llm_max_output_tokens", 8000))

    db_a = args.db if args.db else args.db_a
    db_b = args.db if args.db else args.db_b

    metrics_a = compute_run_metrics(db_a, args.run_id_a, pricing, llm_max_output_tokens)
    metrics_b = compute_run_metrics(db_b, args.run_id_b, pricing, llm_max_output_tokens)

    guardrails = evaluate_guardrails(
        metrics_a,
        metrics_b,
        cost_tolerance_pct=args.cost_tolerance_pct,
        cache_hit_tolerance_pp=args.cache_hit_tolerance_pp,
    )
    verdict = overall_verdict(guardrails, metrics_a, metrics_b)
    print(format_report(metrics_a, metrics_b, guardrails, verdict))


if __name__ == "__main__":
    main()

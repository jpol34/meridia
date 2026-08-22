from __future__ import annotations

import altair as alt
import pandas as pd

from transitforge.dashboard.theme import COLOR_ACCENT, COLOR_CHAMPION


def evolution_chart(gen_history: pd.DataFrame) -> alt.Chart:
    """Best validation performance vs. generation, with a shaded bootstrap-CI band and the
    baseline (generation 0) as a horizontal reference line -- per the spec's "Evolution" view."""
    baseline_score = (
        float(gen_history.iloc[0]["champion_recall_score"]) if not gen_history.empty else 0.0
    )

    has_ci = gen_history["ci_lower"].notna().any()
    band = (
        alt.Chart(gen_history)
        .mark_area(opacity=0.2, color=COLOR_CHAMPION)
        .encode(x="generation:Q", y="ci_lower:Q", y2="ci_upper:Q")
        if has_ci
        else alt.Chart(pd.DataFrame({"generation": [], "ci_lower": [], "ci_upper": []})).mark_area()
    )
    line = (
        alt.Chart(gen_history)
        .mark_line(point=True, color=COLOR_CHAMPION)
        .encode(
            x=alt.X("generation:Q", axis=alt.Axis(tickMinStep=1), title="Generation"),
            y=alt.Y("champion_recall_score:Q", title="Champion recall_score"),
            tooltip=[
                "generation",
                "champion_recall_score",
                "champion_fpr",
                "promoted",
                "candidates_tried",
            ],
        )
    )
    baseline = (
        alt.Chart(pd.DataFrame({"y": [baseline_score]}))
        .mark_rule(color=COLOR_ACCENT, strokeDash=[4, 4])
        .encode(y="y:Q")
    )
    return (band + line + baseline).properties(height=350)


def performance_by_difficulty_chart(records: pd.DataFrame) -> alt.Chart:
    """Recall vs. injected depth (rp_rs as an SNR/depth proxy: easy=0.12, moderate=0.06,
    weak=0.025), one line per generation."""
    return (
        alt.Chart(records)
        .mark_line(point=True)
        .encode(
            x=alt.X("rp_rs:Q", title="Injected Rp/Rs (depth proxy)", sort="descending"),
            y=alt.Y("recall:Q", title="Recall"),
            color=alt.Color("generation:N", title="Generation"),
            tooltip=["generation", "case", "rp_rs", "recall", "n"],
        )
        .properties(height=350)
    )


def pareto_chart(candidates: pd.DataFrame) -> alt.Chart:
    """Detection performance vs. runtime/compute -- one point per candidate, colored by status."""
    df = candidates.dropna(subset=["last_recall_score", "total_runtime_seconds"])
    return (
        alt.Chart(df)
        .mark_circle(size=90, opacity=0.75)
        .encode(
            x=alt.X(
                "total_runtime_seconds:Q", title="Total runtime (s)", scale=alt.Scale(type="log")
            ),
            y=alt.Y("last_recall_score:Q", title="recall_score"),
            color=alt.Color("last_stage:N", title="Stage reached"),
            tooltip=["id", "last_stage", "last_recall_score", "total_runtime_seconds"],
        )
        .properties(height=350)
    )


def cost_efficiency_chart(gen_history: pd.DataFrame, x_col: str, x_title: str) -> alt.Chart:
    return (
        alt.Chart(gen_history)
        .mark_line(point=True, color=COLOR_CHAMPION)
        .encode(
            x=alt.X(f"{x_col}:Q", title=x_title),
            y=alt.Y("champion_recall_score:Q", title="Champion recall_score"),
            tooltip=["generation", "champion_recall_score", x_col],
        )
        .properties(height=280)
    )

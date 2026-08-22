from __future__ import annotations

import streamlit as st

from transitforge.dashboard import queries
from transitforge.dashboard.data_sources import resolve_cache_dir, resolve_db_path
from transitforge.dashboard.theme import (
    configure_page,
    format_bytes,
    format_pct,
    format_seconds,
    format_usd,
)

configure_page("Overview")

st.title("TransitForge — Evolution Overview")
st.caption(
    "A useful research dashboard for the `evolve` autonomous LLM detector-search loop -- "
    "not decorative AI UI. Use the sidebar to drill into generations, candidates, and cost."
)

cache_dir = resolve_cache_dir()
db_path = resolve_db_path(cache_dir)

if not db_path.exists():
    st.warning(
        f"No evolve.db found at `{db_path}`. Run `transitforge evolve` first, or set "
        "`TRANSITFORGE_CACHE_DIR`/`TRANSITFORGE_DASHBOARD_SNAPSHOT_DB` to point at one."
    )
    st.stop()


@st.cache_data(ttl=20)
def _load(db_path_str: str, cache_dir_str: str):
    return queries.load_overview_metrics(db_path_str, cache_dir_str)


metrics = _load(str(db_path), str(cache_dir))

if metrics["run_summary"] is None:
    st.info("No `evolve` runs recorded in this database yet.")
    st.stop()

run = metrics["run_summary"]
st.subheader(
    f"Latest run: `{run['run_id'][:12]}` — dataset `{run['dataset_name']}`, model `{run['model']}`"
)

row1 = st.columns(4)
row1[0].metric(
    "Baseline recall_score",
    f"{metrics['baseline_score']:.3f}" if metrics["baseline_score"] is not None else "n/a",
)
ci = metrics["champion_ci"]
ci_str = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci and ci[0] is not None else ""
row1[1].metric(
    "Champion recall_score",
    f"{metrics['champion_score']:.3f}{ci_str}" if metrics["champion_score"] is not None else "n/a",
    delta=format_pct(metrics["relative_improvement"])
    if metrics["relative_improvement"] is not None
    else None,
)
row1[2].metric("Baseline FPR", format_pct(metrics["baseline_fpr"]))
row1[3].metric("Champion FPR", format_pct(metrics["champion_fpr"]))
st.caption(
    "FPR is relative to each candidate's own weakest genuine detection score, not a raw "
    'existence check -- "n/a" means it never recovered an injected case, not that data is missing.'
)

row2 = st.columns(4)
row2[0].metric("Experiments run", metrics["experiment_count"])
row2[1].metric("Cumulative LLM spend", format_usd(metrics["cumulative_llm_spend_usd"]))
row2[2].metric(
    "Cumulative detector runtime", format_seconds(metrics["cumulative_detector_runtime_seconds"])
)
row2[3].metric("Storage footprint", format_bytes(metrics["storage_footprint_bytes"]))

if (
    metrics["champion_fpr"] is not None
    and metrics["baseline_fpr"] is not None
    and metrics["champion_fpr"] >= metrics["baseline_fpr"]
):
    st.warning(
        "Champion FPR has not improved over baseline -- recall_score alone doesn't penalize a "
        'detector for becoming more "trigger-happy" on the no-injection control case (see '
        "README's Limitations section). FPR is display-only here; it does not gate promotion."
    )

st.caption(
    "Use the sidebar pages for the Evolution graph, difficulty breakdown, Pareto view, cost efficiency, lineage, and candidate detail."
)
